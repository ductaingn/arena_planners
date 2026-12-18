"""Every planner manifest names observation types the pipeline can build."""

from __future__ import annotations

import pathlib

import pytest
import yaml

pytest.importorskip("arena_people_msgs.msg")

from arena_planners.observations.pipeline import _TYPE_REGISTRY  # noqa: E402

_PLANNERS = pathlib.Path(__file__).parents[2] / "planners"


@pytest.mark.parametrize("manifest", sorted(_PLANNERS.glob("*/planner.yaml")), ids=lambda path: path.parent.name)
def test_datasource_types_are_registered(manifest: pathlib.Path):
    observations = yaml.safe_load(manifest.read_text()).get("observations") or {}
    types = {source["type"] for source in (observations.get("datasources") or {}).values()}
    assert types <= _TYPE_REGISTRY.keys()
