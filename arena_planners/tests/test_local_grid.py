from __future__ import annotations

import numpy as np

from arena_planners.observations.data_sources.local_grid import crop
from arena_planners.observations.utils.costmap import CostmapGrid


def test_crop_is_centred_on_the_robot_and_keeps_map_axes():
    data = np.zeros((100, 200), dtype=np.int8)
    data[30, 120] = 77  # x = 1.0 + 120 * 0.1 = 13.0, y = 2.0 + 30 * 0.1 = 5.0
    out = crop(data, 0.1, 1.0, 2.0, 13.05, 5.05, 2.0)
    assert out["grid"].shape == (20, 20)
    assert out["grid"][10, 10] == 77
    np.testing.assert_allclose(out["origin"], [12.0, 4.0])


def test_crop_pads_outside_the_grid_with_zero():
    data = np.full((10, 10), 50, dtype=np.int8)
    out = crop(data, 0.5, 0.0, 0.0, 0.0, 0.0, 4.0)
    assert out["grid"].shape == (8, 8)
    assert (out["grid"][:4, :4] == 0).all() and (out["grid"][4:, 4:] == 50).all()


def test_generator_reads_its_named_source():
    from arena_planners.observations.data_sources.local_grid import LocalGridGenerator

    gen = LocalGridGenerator("zone_patch", source="zones", size_m=1.0)
    grid = CostmapGrid(np.ones((50, 50), dtype=np.int8), 0.1, 0.0, 0.0)
    out = gen.get_observation({"zones": grid, "robot_pose_from_tf": np.array([2.5, 2.5, 0.0])})
    assert out["grid"].shape == (10, 10) and (out["grid"] == 1).all()
    assert (
        gen.get_observation(
            {"zones": CostmapGrid(np.zeros((0, 0), np.int8), 0.0, 0.0, 0.0), "robot_pose_from_tf": np.zeros(3)}
        )
        is None
    )


def test_generator_counts_ticks_without_a_new_grid():
    from arena_planners.observations.data_sources.local_grid import LocalGridGenerator

    gen = LocalGridGenerator("zone_patch", source="zones", size_m=1.0)
    pose = np.array([2.5, 2.5, 0.0])
    old = CostmapGrid(np.ones((50, 50), dtype=np.int8), 0.1, 0.0, 0.0)
    ages = [gen.get_observation({"zones": old, "robot_pose_from_tf": pose})["age_ticks"] for _ in range(3)]
    assert ages == [0, 1, 2]
    new = CostmapGrid(np.ones((50, 50), dtype=np.int8), 0.1, 0.0, 0.0)
    assert gen.get_observation({"zones": new, "robot_pose_from_tf": pose})["age_ticks"] == 0
    gen.reset()
    assert gen.get_observation({"zones": new, "robot_pose_from_tf": pose})["age_ticks"] == 0
