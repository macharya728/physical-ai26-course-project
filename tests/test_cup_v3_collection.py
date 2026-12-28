"""The cup-v3 collection variants and the rollout diagnostics, without the simulator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[1] / "packages" / "simulator" / "src" / "simulator"


def _load(relative: str):
    spec = importlib.util.spec_from_file_location(Path(relative).stem + "_under_test", SRC / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


variants = _load("datagen/collection_variants.py")
diagnostics = _load("utils/stacking_diagnostics.py")


def _env_cfg():
    term = lambda **params: SimpleNamespace(params=params)  # noqa: E731
    cup = lambda: SimpleNamespace(init_state=SimpleNamespace(pos=None))  # noqa: E731
    return SimpleNamespace(
        scene=SimpleNamespace(blue_cup=cup(), pink_cup=cup()),
        events=SimpleNamespace(
            reset_all=SimpleNamespace(params=None),
            cups=term(pose_ranges={}),
            light=term(intensity_range=None, color_temperature_range=None),
            text=term(weights=None),
        ),
        reference_weights=None,
    )


def test_v3_core_covers_more_than_the_evaluation() -> None:
    cfg = _env_cfg()
    variants.apply_variant(cfg, "v3_core")
    for ranges in cfg.events.cups.params["pose_ranges"].values():
        assert ranges["x"][0] < -0.1 and ranges["x"][1] > 0.1 and ranges["y"][0] < -0.1 and ranges["y"][1] > 0.1
    low, high = cfg.events.light.params["intensity_range"]
    assert low < 2500 and high > 8000
    assert cfg.reference_weights == cfg.events.text.params["weights"] == {"name": 0.5, "color": 0.5}


def test_v3_far_only_moves_the_blue_cup_away() -> None:
    cfg = _env_cfg()
    variants.apply_variant(cfg, "v3_far")
    ranges = cfg.events.cups.params["pose_ranges"]
    assert ranges["blue_cup"]["y"][0] > 0 and ranges["pink_cup"]["y"][0] < 0


def test_v2_variants_keep_their_settings() -> None:
    cfg = _env_cfg()
    variants.apply_variant(cfg, "combined")
    assert cfg.events.cups.params["pose_ranges"]["blue_cup"] == {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0.0, 0.0)}
    assert cfg.events.light.params["intensity_range"] == (2500.0, 8000.0)
    for name in (None, "baseline", "position", "lighting", "language", "combined"):
        assert variants.state_machine_options(name, 1) == {}


def test_only_recovery_is_pushed() -> None:
    assert variants.state_machine_options("v3_recovery", 7)["push_seed"] == 7
    assert "push_seed" not in variants.state_machine_options("v3_core", 7)


@pytest.mark.parametrize(
    ("values", "stage"),
    [
        ((0.01, 0.0, 0.2, 0.0), "not_grasped"),
        ((0.20, 0.0, 0.1, 0.0), "dropped"),
        ((0.20, 0.1, 0.0, 0.03), "not_over_pink_cup"),
        ((0.20, 0.2, 0.01, 0.01), "not_lowered"),
    ],
)
def test_failure_stage(values, stage) -> None:
    assert diagnostics.failure_stage(*values) == stage
