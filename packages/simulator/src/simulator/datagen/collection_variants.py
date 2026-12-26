"""Named data-collection settings for comparing datasets (``generate.py --variant``).

Each variant changes only the listed factors of the recording configuration; everything else keeps the
default, so datasets recorded with the same seed differ in those factors alone. The wide ranges are the
ones of ``eval/cup_stacking_eval.py``.

- ``baseline``: the default recording configuration.
- ``position``: wide start positions of both cups.
- ``lighting``: wide light intensity and color temperature.
- ``language``: task text refers to the cups by name or by color, equally often.
- ``combined``: all three.
"""

from __future__ import annotations

_FACTORS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    "position": ("position",),
    "lighting": ("lighting",),
    "language": ("language",),
    "combined": ("position", "lighting", "language"),
}
VARIANTS = tuple(_FACTORS)

_CUP_CENTERS = {"blue_cup": (8.90, 6.48, 1.0), "pink_cup": (9.10, 6.48, 1.0)}
_CUP_JITTER = {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0.0, 0.0)}
_LIGHT_INTENSITY = (2500.0, 8000.0)
_LIGHT_TEMPERATURE = (3000.0, 6500.0)
_REFERENCE_WEIGHTS = {"name": 0.5, "color": 0.5}


def _event_params(env_cfg, key: str) -> dict:
    """Parameters of the one reset event that has the parameter ``key``."""
    matches = [e.params for e in vars(env_cfg.events).values() if key in (getattr(e, "params", None) or {})]
    if len(matches) != 1:
        raise ValueError(f"Expected one reset event with '{key}', found {len(matches)}.")
    return matches[0]


def apply_variant(env_cfg, name: str) -> None:
    """Apply a variant to a cup-stacking recording configuration, before the environment is created."""
    factors = _FACTORS[name]
    if "position" in factors:
        for cup, center in _CUP_CENTERS.items():
            getattr(env_cfg.scene, cup).init_state.pos = center
        _event_params(env_cfg, "pose_ranges")["pose_ranges"] = {cup: dict(_CUP_JITTER) for cup in _CUP_CENTERS}
    if "lighting" in factors:
        params = _event_params(env_cfg, "intensity_range")
        params["intensity_range"] = _LIGHT_INTENSITY
        params["color_temperature_range"] = _LIGHT_TEMPERATURE
    if "language" in factors:
        env_cfg.reference_weights = dict(_REFERENCE_WEIGHTS)
        _event_params(env_cfg, "weights")["weights"] = dict(_REFERENCE_WEIGHTS)
