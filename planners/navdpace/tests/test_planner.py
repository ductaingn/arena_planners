from __future__ import annotations

import importlib.util
import math
import pathlib
import subprocess

import numpy as np
import torch
import yaml

_DIR = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("navdpace_planner", _DIR / "planner.py")
planner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(planner)


def _manifest() -> dict:
    with open(_DIR / "planner.yaml") as fh:
        return yaml.safe_load(fh)


def _patch(cells: dict[tuple[int, int], int], n: int = 80, res: float = 0.1, origin=(-4.0, -4.0)) -> dict:
    grid = np.zeros((n, n), dtype=np.int8)
    for (row, col), v in cells.items():
        grid[row, col] = v
    return {"grid": grid, "resolution": res, "origin": list(origin)}


def _line(y: float, n: int = 24, length: float = 2.0) -> np.ndarray:
    t = np.zeros((n, 3))
    t[:, 0] = np.linspace(length / n, length, n)
    t[:, 1] = y
    return t


def _steered(weight: float = 5.0) -> planner.SteeredNavdpPolicy:
    policy = planner.SteeredNavdpPolicy.__new__(planner.SteeredNavdpPolicy)
    policy.stop_threshold, policy.zone_weight, policy.zone_reject = -3.0, weight, 70
    policy.zones = None
    policy.zone_stats = {"steps": 0, "rescored": 0, "changed": 0, "held": 0}
    return policy


def test_navdp_is_used_unmodified():
    # NavDPACE wraps the NavDP package from outside: that checkout carries no local changes
    status = subprocess.run(["git", "status", "--porcelain"], cwd=planner._NAVDP_DIR, capture_output=True, text=True)
    assert status.returncode == 0 and status.stdout.strip() == ""


def test_manifest_extends_navdp_with_the_zone_inputs():
    with open(planner._NAVDP_DIR / "planner.yaml") as fh:
        base = yaml.safe_load(fh)
    ours = _manifest()
    assert set(ours["config"]) == set(base["config"]) | {"zone_weight", "zone_reject", "zone_guidance"}
    assert ours["config"]["zone_weight"] > 0.0
    sources = ours["observations"]["datasources"]
    assert set(sources) == set(base["observations"]["datasources"]) | {"zones", "zone_patch"}
    assert sources["zones"]["params"]["topic"] == "global_costmap/social_cost_layer/zones"
    assert sources["zone_patch"] == {"type": "LocalGridGenerator", "params": {"source": "zones", "size_m": 8.0}}


def test_package_runs_in_the_navdp_environment():
    pkg = (_DIR / "package.xml").read_text()
    assert "<name>arena_planners_navdp</name>" in pkg
    assert (_DIR / "COLCON_IGNORE").is_file()


def test_zone_costs_map_robot_frame_waypoints_onto_the_patch():
    # a zone 1 m ahead of a robot at the origin facing +x: cell (row 40, col 50) holds x 1.0-1.1, y 0.0-0.1
    patch = _patch({(40, c): 90 for c in range(45, 56)})
    cand = np.stack([_line(0.05), _line(0.55)])
    cost, enters = planner.zone_costs(cand, np.zeros(3), patch, reject=70)
    assert enters.tolist() == [True, False]
    assert cost[0] > 0.0 and cost[1] == 0.0


def test_zone_costs_follow_the_robot_heading():
    # robot facing +y: "ahead" is +y in the map, so the zone must lie at row 50 (y 1.0), col 40 (x 0.0)
    patch = _patch({(r, 40): 90 for r in range(45, 56)})
    _, enters = planner.zone_costs(np.stack([_line(-0.05)]), np.array([0.0, 0.0, math.pi / 2]), patch, reject=70)
    assert enters.tolist() == [True]


def test_steering_drops_a_candidate_through_a_zone_and_holds_when_none_is_left():
    policy = _steered()
    cand = np.stack([_line(0.05), _line(0.55)])
    values = np.array([2.0, 1.0])  # the critic prefers the straight line through the zone
    patch = _patch({(40, c): 90 for c in range(45, 56)})
    np.testing.assert_allclose(policy._steer(cand, values, np.zeros(3), patch), cand[1])
    assert policy.zone_stats["changed"] == 1
    blocked = _patch({(r, c): 90 for r in range(35, 50) for c in range(45, 56)})
    held = policy._steer(cand, values, np.zeros(3), blocked)
    assert not held.any() and policy.zone_stats["held"] == 1


def test_without_zones_it_is_plain_navdp(monkeypatch):
    policy = _steered()
    called = []
    monkeypatch.setattr(planner.navdp.NavdpPolicy, "predict", lambda self, *a: called.append(a) or "navdp")
    assert policy.predict(np.zeros(3), None, None, np.zeros(3)) == "navdp"
    policy.zones, policy.zone_weight = _patch({}), 0.0
    assert policy.predict(np.zeros(3), None, None, np.zeros(3)) == "navdp"
    assert len(called) == 2 and policy.zone_stats["steps"] == 2


def test_the_planner_hands_the_zone_patch_to_the_policy_and_logs_stats(monkeypatch, caplog):
    policy = _steered()
    policy.reset = lambda: None
    seen = []
    monkeypatch.setattr(planner.navdp.Navdp, "step", lambda self, f: seen.append(self.policy.zones))
    nav = planner.Navdpace(policy, 0, 1.5)
    patch = _patch({})
    nav.step({"zone_patch": patch})
    assert seen == [patch]
    policy.zone_stats["steps"] = 3
    nav.reset({})
    assert "navdpace zone_stats" in caplog.text and policy.zone_stats["steps"] == 0


def test_zone_guidance_pushes_waypoints_out_of_a_zone():
    # a zone band (cell centres y 0.05-0.35 m) from x 0.5 m on; a straight candidate along its lower edge (y = 0) sits
    # on the cost slope and must be pushed to -y
    grid = np.zeros((80, 80), dtype=np.int8)
    grid[40:44, 45:] = 90
    patch = {"grid": grid, "resolution": 0.1, "origin": [-4.0, -4.0]}
    actions = torch.zeros((1, 24, 3))
    actions[:, :, 0] = 0.4  # 0.1 m forward per step (cumsum / 4)
    step = planner.zone_guidance(patch, np.zeros(3), 1.0, torch.device("cpu"))(actions)
    assert step.shape == actions.shape
    assert step[..., 1].sum() < 0.0
    free = planner.zone_guidance({**patch, "grid": np.zeros_like(grid)}, np.zeros(3), 1.0, torch.device("cpu"))(actions)
    assert float(free.abs().max()) == 0.0


def test_guided_network_adds_the_zone_step_to_xnavdp_guidance(monkeypatch):
    base = torch.ones((2, 24, 3))
    monkeypatch.setattr(planner.navdp.NavDP_Policy_Embodiment, "pinv_corrected_velocity", lambda self, *a, **k: base)
    net = planner._GuidedNetwork.__new__(planner._GuidedNetwork)
    assert torch.equal(net.pinv_corrected_velocity(torch.zeros_like(base), base), base)
    net.zone_step = lambda x: torch.full_like(x, 2.0)
    assert torch.equal(net.pinv_corrected_velocity(torch.zeros_like(base), base), base + 2.0)
