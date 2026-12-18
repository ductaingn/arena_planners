"""NavDPACE: NavDP steered by capability zones, for the arena_planners bridge.

NavDP (or X-NavDP) proposes candidate trajectories from RGB-D as usual; NavDPACE steers its choice with the capability
zones of the social cost layer (`<layer>/zones`, cells 0-99), a crop of which arrives as the `zone_patch` feature:

* L3b method 1, re-scoring (NavDP): pick by critic - zone_weight * mean zone cost along each candidate, drop a candidate
  with a waypoint on a core cell (>= zone_reject), and hold still (yield) when none is left.
* L3b method 2, guided sampling (X-NavDP): the zone-cost gradient is added to X-NavDP's own sampler guidance.

The zones come from whatever people the layer reads (its `peds_topic`): ground truth for the oracle check, perceived
people for the proposed planner. NavDPACE itself never sees a person, only the zone grid.

The NavDP planner package is used unmodified: its model code, checkpoints and environment (package.xml carries its
package name, and COLCON_IGNORE keeps colcon from building this directory twice).
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import pathlib
import sys

import numpy as np
import torch
from arena_planners.sdk import Step, load_manifest, main_loop

_DIR = pathlib.Path(__file__).parent
_NAVDP_DIR = _DIR.parent / "navdp"


def _load_navdp():
    """NavDP's planner module, by path (this file is also called planner.py, so a plain import would find itself)."""
    if str(_NAVDP_DIR) not in sys.path:
        sys.path.insert(1, str(_NAVDP_DIR))  # for its navdp_model package
    spec = importlib.util.spec_from_file_location("navdp_planner", _NAVDP_DIR / "planner.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["navdp_planner"] = module
    spec.loader.exec_module(module)
    return module


navdp = _load_navdp()

_log = logging.getLogger("navdpace")


def zone_costs(trajectories: np.ndarray, pose: np.ndarray, patch: dict, reject: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean zone cost (0-1) along each robot-frame candidate `(S, T, 3)`, and whether it enters a core zone (a waypoint
    on a cell >= `reject`). `patch` is a LocalGridGenerator crop of the zone grid (cells 0-99, map axes)."""
    grid = np.asarray(patch["grid"], dtype=np.int16)
    res = float(patch["resolution"])
    ox, oy = (float(v) for v in patch["origin"])
    c, s_ = math.cos(float(pose[2])), math.sin(float(pose[2]))
    x, y = trajectories[..., 0], trajectories[..., 1]
    wx = float(pose[0]) + c * x - s_ * y
    wy = float(pose[1]) + s_ * x + c * y
    col = np.floor((wx - ox) / res).astype(int)
    row = np.floor((wy - oy) / res).astype(int)
    inside = (row >= 0) & (row < grid.shape[0]) & (col >= 0) & (col < grid.shape[1])
    cells = np.zeros(row.shape, dtype=np.int16)
    cells[inside] = grid[row[inside], col[inside]]
    cells = np.clip(cells, 0, 99)
    return cells.mean(axis=-1) / 99.0, (cells >= reject).any(axis=-1)


def zone_guidance(patch: dict, pose: np.ndarray, weight: float, device: torch.device):
    """A callable mapping predicted clean actions `(N, T, 3)` to `-weight * d(mean zone cost along the waypoints
    cumsum(actions / 4)) / d(actions)`. The patch is sampled bilinearly, so the step pushes waypoints down the zone's
    slope."""
    grid = torch.as_tensor(np.asarray(patch["grid"], dtype=np.float32) / 99.0, device=device)[None, None]
    res = float(patch["resolution"])
    ox, oy = (float(v) for v in patch["origin"])
    h, w = grid.shape[-2:]
    c, s_ = math.cos(float(pose[2])), math.sin(float(pose[2]))
    px, py = float(pose[0]), float(pose[1])

    def step(actions: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            a = actions.detach().float().requires_grad_(True)
            traj = torch.cumsum(a / 4.0, dim=1)
            wx = px + c * traj[..., 0] - s_ * traj[..., 1]
            wy = py + s_ * traj[..., 0] + c * traj[..., 1]
            gx = ((wx - ox) / res - 0.5) / max(w - 1, 1) * 2 - 1
            gy = ((wy - oy) / res - 0.5) / max(h - 1, 1) * 2 - 1
            pts = torch.stack([gx, gy], dim=-1)[None]  # (1, N, T, 2)
            cost = torch.nn.functional.grid_sample(grid, pts, align_corners=True, padding_mode="zeros")
            cost.mean(dim=-1).sum().backward()
        return (-weight * a.grad).to(actions.dtype)

    return step


class SteeredNavdpPolicy(navdp.NavdpPolicy):
    """NavDP's 16 candidates, chosen by critic and zone cost (method 1). Without zones (or at weight 0) it is NavDP."""

    def __init__(self, device: torch.device, stop_threshold: float, zone_weight: float, zone_reject: int) -> None:
        super().__init__(device, stop_threshold)
        self.zone_weight = zone_weight
        self.zone_reject = zone_reject
        self.zones: dict | None = None
        self.zone_stats = {"steps": 0, "rescored": 0, "changed": 0, "held": 0}

    def predict(self, goal: np.ndarray, rgb: np.ndarray, depth: np.ndarray, robot_pose: np.ndarray) -> np.ndarray:
        self.zone_stats["steps"] += 1
        if self.zone_weight <= 0.0 or self.zones is None:
            return super().predict(goal, rgb, depth, robot_pose)
        images = self.memory.push(navdp.process_image(rgb))
        depths = navdp.process_depth(depth)[np.newaxis]
        goals = navdp.clip_goal_navdp(goal)[np.newaxis]
        sample_num = navdp.VARIANTS["navdp"].sample_num
        everything, values, _, _ = self.network.predict_pointgoal_action(goals, images, depths, sample_num=sample_num)
        return self._steer(everything[0], values[0], robot_pose, self.zones)

    def _steer(self, candidates: np.ndarray, values: np.ndarray, pose: np.ndarray, zones: dict) -> np.ndarray:
        cost, enters = zone_costs(candidates, pose, zones, self.zone_reject)
        score = values - self.zone_weight * cost
        score[enters] = -np.inf
        self.zone_stats["rescored"] += 1
        if not np.isfinite(score).any():
            self.zone_stats["held"] += 1
            return np.zeros_like(candidates[0])
        best = int(np.argmax(score))
        self.zone_stats["changed"] += best != int(np.argmax(values))
        if values[best] < self.stop_threshold:  # NavDP's own no-safe-candidate turn, on the chosen side
            turn = candidates[best].copy()
            turn[:, 0] = 0.0
            turn[:, 1] = np.sign(turn[:, 1].mean())
            return turn
        return candidates[best]


class _GuidedNetwork(navdp.NavDP_Policy_Embodiment):
    """X-NavDP's network with the zone-cost step added to its own trajectory guidance (so it is scaled by X-NavDP's
    per-candidate guidance factor, and off while X-NavDP is stuck). No parameters of its own: the loaded network's
    class is swapped to this one."""

    zone_step = None

    def pinv_corrected_velocity(self, pred_original_sample, naction, *args, **kwargs):
        g = super().pinv_corrected_velocity(pred_original_sample, naction, *args, **kwargs)
        if self.zone_step is not None:
            g = g + self.zone_step(pred_original_sample.detach())
        return g


class GuidedXNavdpPolicy(navdp.XNavdpPolicy):
    """X-NavDP with zone-cost guidance in its sampler (method 2)."""

    def __init__(self, device: torch.device, embodiment: int, seed: int, zone_guidance: float) -> None:
        super().__init__(device, embodiment, seed)
        self.network.__class__ = _GuidedNetwork
        self.zone_guidance = zone_guidance
        self.zones: dict | None = None
        self.zone_stats = {"steps": 0, "rescored": 0, "changed": 0, "held": 0}

    def predict(self, goal: np.ndarray, rgb: np.ndarray, depth: np.ndarray, robot_pose: np.ndarray) -> np.ndarray:
        self.zone_stats["steps"] += 1
        guided = self.zone_guidance > 0.0 and self.zones is not None
        self.network.zone_step = zone_guidance(self.zones, robot_pose, self.zone_guidance, self.device) if guided else None
        self.zone_stats["rescored"] += guided
        return super().predict(goal, rgb, depth, robot_pose)


class Navdpace(navdp.Navdp):
    """NavDP's bridge-facing planner, with the zone patch handed to the policy each step."""

    def reset(self, initial_state: dict | None) -> None:
        stats = self.policy.zone_stats
        if stats["steps"]:  # the previous episode's steering, so a run log shows it took effect
            _log.warning("navdpace zone_stats %s stale_patches %d", stats, self.zone_stale)
            self.policy.zone_stats = dict.fromkeys(stats, 0)
        self.zone_stale = 0
        super().reset(initial_state)

    zone_max_age = 5  # ticks; build() sets it from the config
    zone_stale = 0  # ticks this episode with a zone crop too old to use

    def step(self, features: dict) -> Step:
        # the layer stops publishing zones while it has no people (a perceived track lost, nobody in view), which
        # leaves its last grid in the bridge: a crop that many ticks old steers nothing (plain NavDP) instead of
        # avoiding a person who is no longer there
        patch = features.get("zone_patch")
        fresh = patch is not None and int(patch.get("age_ticks", 0)) <= self.zone_max_age
        self.policy.zones = patch if fresh else None
        self.zone_stale += patch is not None and not fresh
        stats = self.policy.zone_stats
        if stats["steps"] and stats["steps"] % 100 == 0:  # running totals: a run's last episode never sees a reset
            _log.warning("navdpace zone_stats (running) %s stale_patches %d", stats, self.zone_stale)
        return super().step(features)


_planner: Navdpace | None = None


def build(config: dict) -> Navdpace:
    variant = navdp.variant_from_config(config)
    device = navdp.select_device(str(config.get("device", "auto")))
    seed = int(config.get("seed", 0))
    policy: SteeredNavdpPolicy | GuidedXNavdpPolicy
    if variant.name == "navdp":
        weight = float(os.environ.get("NAVDPACE_ZONE_WEIGHT", config.get("zone_weight", 2.0)))
        policy = SteeredNavdpPolicy(device, float(config.get("stop_threshold", -3.0)), weight,
                                    int(config.get("zone_reject", 70)))
    else:
        guide = float(os.environ.get("NAVDPACE_ZONE_GUIDANCE", config.get("zone_guidance", 0.0)))
        policy = GuidedXNavdpPolicy(device, navdp.embodiment_from_config(config), seed, guide)
    planner = Navdpace(policy, seed, float(config.get("flip_pause_s", 1.5)))
    planner.zone_max_age = int(config.get("zone_max_age_ticks", 5))
    return planner


def on_init(config: dict) -> None:
    global _planner
    _planner = build(config)
    p = _planner.policy
    _log.warning("navdpace: %s on %s, zone weight %s, guidance %s", p.network.__class__.__name__, p.device,
                 getattr(p, "zone_weight", "-"), getattr(p, "zone_guidance", "-"))


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    assert _planner is not None
    _planner.reset(initial_state)


def step(features: dict) -> Step:
    assert _planner is not None
    return _planner.step(features)


if __name__ == "__main__":
    logging.basicConfig()
    manifest = load_manifest(_DIR / "planner.yaml")
    main_loop(step, manifest=manifest, on_reset=on_reset, on_init=on_init)
