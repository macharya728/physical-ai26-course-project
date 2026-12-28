"""Named data-collection settings for comparing datasets (``generate.py --variant``).

Each variant changes only the listed factors of the recording configuration; everything else keeps the
default, so datasets recorded with the same seed differ in those factors alone. The wide ranges are the
ones of ``eval/cup_stacking_eval.py``.

- ``baseline``: the default recording configuration.
- ``position``: wide start positions of both cups.
- ``lighting``: wide light intensity and color temperature.
- ``language``: task text refers to the cups by name or by color, equally often.
- ``combined``: all three.

The ``v3_*`` variants are the parts of the cup-v3 dataset. All of them vary both cup positions, the light and
the task text in every episode, over ranges wider than the evaluation's, with the gripper always at the same yaw
(the cups are round) and the careful motion of ``CupStackingStateMachine``:

- ``v3_core``: both cups anywhere in the wide range.
- ``v3_far``: the blue cup only on the side far from the arm.
- ``v3_recovery``: as ``v3_core``, with a random arm start pose and sideways pushes while the arm travels.
"""

from __future__ import annotations

_FACTORS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    "position": ("position",),
    "lighting": ("lighting",),
    "language": ("language",),
    "combined": ("position", "lighting", "language"),
}

_V3_WIDE = {"x": (-0.13, 0.13), "y": (-0.13, 0.13), "z": (0.0, 0.0)}
_V3_POSE_RANGES: dict[str, dict[str, dict[str, tuple[float, float]]]] = {
    "v3_core": {"blue_cup": _V3_WIDE, "pink_cup": _V3_WIDE},
    "v3_far": {"blue_cup": {**_V3_WIDE, "y": (0.045, 0.13)}, "pink_cup": _V3_WIDE},
    "v3_recovery": {"blue_cup": _V3_WIDE, "pink_cup": _V3_WIDE},
}
_V3_LIGHT_INTENSITY = (2000.0, 9000.0)
_V3_LIGHT_TEMPERATURE = (2700.0, 7000.0)
_V3_START_JOINT_OFFSET = (-0.05, 0.05)  # rad, on every arm joint (v3_recovery)

VARIANTS = (*_FACTORS, *_V3_POSE_RANGES)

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


def _set_positions(env_cfg, pose_ranges: dict[str, dict]) -> None:
    for cup, center in _CUP_CENTERS.items():
        getattr(env_cfg.scene, cup).init_state.pos = center
    _event_params(env_cfg, "pose_ranges")["pose_ranges"] = {cup: dict(ranges) for cup, ranges in pose_ranges.items()}


def _set_lighting(env_cfg, intensity: tuple[float, float], temperature: tuple[float, float]) -> None:
    params = _event_params(env_cfg, "intensity_range")
    params["intensity_range"] = intensity
    params["color_temperature_range"] = temperature


def _set_language(env_cfg) -> None:
    env_cfg.reference_weights = dict(_REFERENCE_WEIGHTS)
    _event_params(env_cfg, "weights")["weights"] = dict(_REFERENCE_WEIGHTS)


def _randomize_start_pose(env_cfg) -> None:
    """Reset event, after the reset to the default pose: offset every arm joint, not the fingers."""
    from isaaclab.envs.mdp import reset_joints_by_offset
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    env_cfg.events.randomize_start_pose = EventTermCfg(
        func=reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": _V3_START_JOINT_OFFSET,
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"]),
        },
    )


def apply_variant(env_cfg, name: str) -> None:
    """Apply a variant to a cup-stacking recording configuration, before the environment is created."""
    if name in _V3_POSE_RANGES:
        _set_positions(env_cfg, _V3_POSE_RANGES[name])
        _set_lighting(env_cfg, _V3_LIGHT_INTENSITY, _V3_LIGHT_TEMPERATURE)
        _set_language(env_cfg)
        if name == "v3_recovery":
            _randomize_start_pose(env_cfg)
        return
    factors = _FACTORS[name]
    if "position" in factors:
        _set_positions(env_cfg, {cup: _CUP_JITTER for cup in _CUP_CENTERS})
    if "lighting" in factors:
        _set_lighting(env_cfg, _LIGHT_INTENSITY, _LIGHT_TEMPERATURE)
    if "language" in factors:
        _set_language(env_cfg)


def state_machine_options(name: str | None, seed: int) -> dict:
    """Keyword arguments of ``CupStackingStateMachine`` for a variant (``None``: no variant)."""
    if name not in _V3_POSE_RANGES:
        return {}
    options = {"yaw_offset_range": (0.0, 0.0), "careful": True}
    if name == "v3_recovery":
        options["push_seed"] = seed
    return options
