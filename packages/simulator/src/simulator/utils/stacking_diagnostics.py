"""How far a cup-stacking rollout episode got, for the per-episode log of ``scripts/rollout.py``.

``StackingTracker.update`` is called before every ``env.step``, because an env that ends its episode is reset inside
that step. The last values are therefore those one step before the end.
"""

from __future__ import annotations

import math

LIFTED_M = 0.03  # the blue cup counts as lifted this far above its start height
XY_TOLERANCE_M = 0.02  # as in eval/cup_stacking_eval.py


def failure_stage(max_rise: float, final_rise: float, final_dx: float, final_dy: float) -> str:
    """Where a failed episode ended; lengths in metres, ``final_dx``/``final_dy`` from the pink to the blue cup."""
    if max_rise < LIFTED_M:
        return "not_grasped"
    if final_rise < LIFTED_M:
        return "dropped"
    if max(abs(final_dx), abs(final_dy)) > XY_TOLERANCE_M:
        return "not_over_pink_cup"
    return "not_lowered"


class StackingTracker:
    """Follows the hand and both cups of every env through one round of episodes."""

    @staticmethod
    def supports(env) -> bool:
        return {"blue_cup", "pink_cup"} <= set(env.scene.rigid_objects)

    def __init__(self, env):
        self._scene = env.scene
        self._hand = env.scene["robot"].find_bodies("panda_hand")[0][0]
        blue, pink = self._cups()
        self._start_z = [p[2] for p in blue]
        self._start_pink = pink
        self._closed = [False] * env.num_envs
        self._grasps: list[list[float]] = [[] for _ in range(env.num_envs)]  # hand to blue cup, xy, at each closing
        self._release: list[list[float] | None] = [None] * env.num_envs  # pink to blue cup at the last opening
        self._max_rise = [0.0] * env.num_envs
        self._last = list(zip(blue, pink))

    def _cups(self) -> tuple[list, list]:
        return tuple(self._scene[name].data.root_pos_w.tolist() for name in ("blue_cup", "pink_cup"))

    def update(self, actions, done_mask) -> None:
        """Record the state the ``actions`` are about to be applied to, for envs that are still running."""
        blue, pink = self._cups()
        hand = self._scene["robot"].data.body_pos_w[:, self._hand].tolist()
        gripper, done = actions[:, 7].tolist(), done_mask.tolist()
        for e in range(len(done)):
            if done[e]:
                continue
            closing = gripper[e] < 0
            if closing and not self._closed[e]:
                self._grasps[e].append(math.dist(hand[e][:2], blue[e][:2]))
            if self._closed[e] and not closing:
                self._release[e] = [round((b - p) * 1000, 1) for b, p in zip(blue[e], pink[e])]
            self._closed[e] = closing
            self._max_rise[e] = max(self._max_rise[e], blue[e][2] - self._start_z[e])
            self._last[e] = (blue[e], pink[e])

    def result(self, env_id: int, succeeded: bool) -> dict:
        blue, pink = self._last[env_id]
        dx, dy, dz = (b - p for b, p in zip(blue, pink))
        final_rise = blue[2] - self._start_z[env_id]
        grasps = self._grasps[env_id]
        return {
            "stage": "stacked" if succeeded else failure_stage(self._max_rise[env_id], final_rise, dx, dy),
            "gripper_closings": len(grasps),
            "first_grasp_offset_mm": round(grasps[0] * 1000, 1) if grasps else None,
            "best_grasp_offset_mm": round(min(grasps) * 1000, 1) if grasps else None,
            "blue_cup_max_rise_mm": round(self._max_rise[env_id] * 1000, 1),
            "release_offset_mm": self._release[env_id],
            "final_offset_mm": [round(v * 1000, 1) for v in (dx, dy, dz)],
            "pink_cup_moved_mm": round(math.dist(pink[:2], self._start_pink[env_id][:2]) * 1000, 1),
        }
