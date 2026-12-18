# arena_social_cost_layer

Nav2 `costmap_2d::Layer` that paints social cost from `arena_peds` (`arena_people_msgs/PedestrianFrame`): a super-Gaussian personal-space disk around every pedestrian (an anisotropic one around wheelchair users and pushed wheelchairs, below), widened for the `SURPRISED`/`CURIOUS` and `PANIC`/`THREATENING` animation states, plus a capsule along the segment between every pair of pedestrians sharing an active `interaction_id`, weighted per interaction kind by `interaction_weights`. Both terms stop at a hard radius (`personal_space_radius`, `group_extra_radius`), the sigmas set the falloff inside it and `falloff_shape` is the super-Gaussian exponent (1.0 is a plain Gaussian, larger values flatten the core and sharpen the edge).

Parameters under `<layer name>.`: `enabled`, `peds_topic`, `personal_space_radius`, `personal_space_sigma`, `group_extra_radius`, `group_sigma`, `falloff_shape`, `max_cost_value` (clamped to `INSCRIBED_INFLATED_OBSTACLE - 1`, 252), `stale_timeout` (seconds, older pedestrian messages are ignored), `cost_scale` and `cost_bias` (gain and floor on the normalized cost), `interaction_weights` (weight of the group term per interaction kind, a list indexed by humansim's `InteractionType`, a missing or zero entry paints no capsule for that kind), `anisotropic_classes`, `agent_types_dir`, `push_interaction_type`, `wheelchair_sigma_front`, `wheelchair_sigma_back`, `wheelchair_sigma_side`, `wheelchair_front_speed_gain`, `wheelchair_amplitude`, `wheelchair_cutoff` (the anisotropic term below, defaults 1.2, 0.9, 0.45 m, 0.5 s, 1.0, 2.5; it shares `falloff_shape`), `capability_zones`, `front_margin`, `back_margin`, `side_margin`, `path_ahead`, `min_peak`, `zone_shape`, `zone_cutoff`, `robot_half_width`, `robot_speed`, `aid_cost` (the hardship zones below, off by default).

Wheelchair users get an anisotropic Gaussian instead of the disk, aligned with their heading: `wheelchair_sigma_front` ahead (growing by `wheelchair_front_speed_gain` times the speed), `wheelchair_sigma_back` behind and the narrower `wheelchair_sigma_side` beside, so passing ahead of or behind a chair costs more than passing beside it; nothing is painted past `wheelchair_cutoff` sigmas, `wheelchair_amplitude` is its peak. A chair being pushed (an active `push_interaction_type`, humansim's `PUSH_WHEELCHAIR` = 13) is painted as one body from the pusher to the rider along the chair's heading, with no disk for the pusher and no capsule for the pair. Which pedestrians count as wheelchair users is ground truth from humansim: the `interaction_class` of the pedestrian's `agent_type` (a builtin name, or a scenario yaml path whose `extends` chain is followed like humansim does), matched against `anisotropic_classes` (default `["wheelchair"]`, the class of `wheelchair_manual` and `wheelchair_electric`). Builtin types are read from `agent_types_dir`, by default `arena_humansim`'s share `config/agent_types`; a type that cannot be read is warned about once and treated as a plain pedestrian.

With `capability_zones: true` every pedestrian, and every pushed pair as one body, gets instead a hardship zone: the harder it is for them to get out of the robot's way, the costlier and longer their zone. What it paints alone is also published as an `OccupancyGrid` on `<layer name>/zones` (four times a second, 0 to 99 like Nav2's costmaps), so RViz and figures can show exactly the layer's share of the costmap.

The abilities are read from the pedestrian's own agent type (a builtin name or a scenario yaml, following `extends` and merging `perception`, `local_planner_params` and `locomotion` key by key as humansim does, distributions at their mean), so a scenario that changes one ability changes the zone. In a point's person-frame coordinates (ξ ahead along the heading, η sideways), with the footprint spanning ξ in [-β, φ] and |η| ≤ b, the cost is

    c = C_max · (A_min + (1 - A_min) h) · 2^(-ρ^k),    0 past ρ > zone_cutoff
    ρ² = (δ_f / (m_f + v τ + h L))² + (δ_b / m_b)² + (δ_s / (m_s (1 + h)))²
    δ_f = max(0, ξ - φ),  δ_b = max(0, -β - ξ),  δ_s = max(0, |η| - b)
    h = min(1, (τ + t_move) / (r / (v_r + v)));  h = 1 if r = 0 (does not sense the robot) or the type does not yield
    t_move = D / v_max                                               sidesteps (holonomic)
           = arccos(1 - D ω / v_max) / ω                             turns to move sideways, D ω ≤ v_max
           = π / (2 ω) + (D - v_max / ω) / v_max                     turns, D ω > v_max
    D = b + b_r + m_s

so the cost is half its peak exactly one reach (the denominators) out of the footprint. Inside an aid's outline the cost is `aid_cost` · C_max whatever h.

| Symbol | Meaning | Value or source |
|---|---|---|
| r | distance at which the person senses the robot | type: `vision_range` shifted by `robot_awareness` detection, `proximity_sense`, or `cane_reach`, the farthest; 0 with `robot_awareness: blind` |
| τ | reaction time | type: `local_planner_params.relaxation_time` (0.5 s default) |
| v_max | top speed | type: `max_velocity` |
| ω | top turning rate | type: `pivot_angular_velocity` |
| holonomic / turns | whether they can sidestep | type: `locomotion.kinematics` (`along_heading` turns); a pushed pair always turns |
| yields | whether they give way at all | type: `robot_awareness` `yields` |
| b, φ, β | footprint half-width, front and back reach | `Pedestrian.radius`, `locomotion.footprint_length`, the cane rectangle, `Pedestrian.device.footprint` |
| v | the person's speed | `Pedestrian.twist` |
| v_r | the robot's top speed: hardship is for the worst case, the robot driving straight at them while they walk on (gap closing at v_r + v) | `robot_speed`, 0.5 m/s |
| b_r | robot half-width | `robot_half_width`, default the costmap's inscribed radius |
| m_f | margin ahead | `front_margin`, 0.45 m (Hall's intimate distance) |
| m_b | margin behind | `back_margin`, 0.30 m |
| m_s | margin beside | `side_margin`, 0.30 m |
| L | path kept free ahead of someone who cannot get out of the way | `path_ahead`, 1.5 m |
| A_min | peak at hardship 0, as a share of C_max | `min_peak`, 0.7 |
| k | steepness of the edge | `zone_shape`, 4 |
| C_max | the layer's top cost | `max_cost_value` |

The aid outline is the posed one from `Pedestrian.device.footprint`, else the cane rectangle, the `locomotion.footprint_length` capsule, or the body disk for an aid with neither (an IV stand). A pushed pair takes the pusher's senses and the chair's speed and turning.

Robots on the Nav2 adapter load it into both costmaps with the `social_cost_layer` Nav2 overlay, `robot.mobile.params_overlay:=social_cost_layer` (`mobile.params_overlay: social_cost_layer` in a benchmark contest); the parameter blocks live in `arena_robots/config/nav2/overlays/social_cost_layer.yaml`.

`cost_math.hpp` holds the pure cost functions, covered by `test/test_cost_math.cpp`; `agent_class.hpp` resolves the classes, covered by `test/test_agent_class.cpp`:

```bash
arena build arena_social_cost_layer
arena test arena_social_cost_layer
```
