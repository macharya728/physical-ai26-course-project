"""Cup-stacking evaluation with cup positions beyond those of ``cup_stacking_eval.py``.

A stand-in for the private evaluation, which uses other cup positions. Everything but the ranges below is inherited
from ``cup_stacking_eval.py``, which stays the official evaluation.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from cup_stacking_eval import CupStackingEvalEnvCfg  # scripts/rollout.py puts this folder on sys.path

_WIDE = {"x": (-0.13, 0.13), "y": (-0.13, 0.13), "z": (0.0, 0.0)}


@configclass
class CupStackingWideEvalEnvCfg(CupStackingEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        terms = [e for e in vars(self.events).values() if "pose_ranges" in (getattr(e, "params", None) or {})]
        assert len(terms) == 1, "expected one reset event that places the cups"
        terms[0].params["pose_ranges"] = {cup: dict(_WIDE) for cup in ("blue_cup", "pink_cup")}


TASK_ID = "Local-CupStacking-WideEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupStackingWideEvalEnvCfg"},
)
