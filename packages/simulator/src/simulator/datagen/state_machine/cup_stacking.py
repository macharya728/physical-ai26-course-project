"""State machine for the Franka cup-stacking task."""

from __future__ import annotations

import math
import random

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
_BLUE_CUP_NAME = "blue_cup"
_PINK_CUP_NAME = "pink_cup"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

_HOVER_Z_OFFSET = 0.15
_GRASP_Z_OFFSET = 0.08
_LIFT_Z_OFFSET = 0.25
_RELEASE_Z_OFFSET = 0.09  # height of the blue cup above the pink cup when it is let go
_REACHED_TOLERANCE = 0.008  # a phase in _EARLY_EXIT_PHASES ends once the hand is this close (m) to its target
_EARLY_EXIT_PHASES = (1, 4, 5)
# With ``careful``: phase 3 ends once the cup has risen this far (m), after at most this many steps.
_CAREFUL_LIFT_HEIGHT = 0.155
_CAREFUL_LIFT_STEPS = 150
# With ``careful``: the resting height of the stacked cup, so that it is not pressed down, and the distance to
# the target at which phase 5 ends. Over the last _CAREFUL_SLOW_ZONE metres the commanded step is limited, because a
# cup that lands at full speed can be thrown off sideways.
_CAREFUL_RELEASE_Z_OFFSET = 0.093
_CAREFUL_REACHED_TOLERANCE = 0.003
_CAREFUL_LOWER_STEPS = 140
_CAREFUL_SLOW_ZONE = 0.03
_CAREFUL_SLOW_DELTA = 0.006
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)

# Pushes (``push_seed``): the executed command gets an extra sideways hand motion for a few steps while the arm
# travels. They end early enough in phase 0 for the arm to be back on course before it goes down to the cup.
_PUSH_PHASES = {0: (1.0, (40, 110)), 4: (0.5, (5, 40))}  # phase: (probability, range of the first step)
_PUSH_STEPS = (10, 20)
_PUSH_DELTA = (0.010, 0.025)  # m, added to the commanded hand motion of every step of a push

# Same check as eval/cup_stacking_eval.py, so that every saved demonstration would count in a rollout.
_SUCCESS_XY_TOLERANCE = 0.02
_SUCCESS_Z_RANGE = (0.08, 0.10)

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1

# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class CupStackingStateMachine(StateMachineBase):
    """Scripted Franka policy for placing the blue cup on the pink cup.

    The cup-stacking environment inherits ``SingleArmFrankaTaskEnvCfg``.  When
    configured with the Franka keyboard/gamepad action setup, the action vector
    is:

    ``[panda_joint1, ..., panda_joint7, gripper]``.

    This state machine therefore tracks world-space waypoints internally and
    converts clipped end-effector pose errors into joint-position targets before
    returning actions.
    """

    MAX_STEPS: int = 800

    def __init__(
        self,
        yaw_offset_range: tuple[float, float] = _GRIPPER_DOWN_YAW_OFFSET_RANGE,
        careful: bool = False,
        push_seed: int | None = None,
    ) -> None:
        """
        Args:
            yaw_offset_range: Range of the gripper's random rotation about the vertical axis, per episode.
            careful: Lift the cup clear of the pink cup before moving sideways, bring the held cup, not the hand,
                over the pink cup, let go only when the hand has almost stopped, and retreat straight up.
                Otherwise a cup far from the arm, which rises more slowly, can hit the pink cup on the way, and
                the hand is still moving down when it lets go and drags the cup sideways.
            push_seed: Seed of random sideways pushes (``disturb``); ``None`` for none.
        """
        self._yaw_offset_range = yaw_offset_range
        self._careful = careful
        self._push_rng = None if push_seed is None else random.Random(f"{push_seed}:push")
        self._pushes: list[dict[int, tuple[int, int, float, float]]] = []
        self._rest_yaw_w: torch.Tensor | None = None
        self._blue_start_z: torch.Tensor | None = None
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._rest_joint_pos: torch.Tensor | None = None
        self._home_start_pos: torch.Tensor | None = None
        self._blue_lift_target_w: torch.Tensor | None = None
        self._pink_above_target_w: torch.Tensor | None = None
        self._pink_stack_target_w: torch.Tensor | None = None
        self._pink_retreat_target_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._release_pos_w: torch.Tensor | None = None
        self._target_reached: bool = False
        self._event: int = 0
        # Longest duration of each phase. Those in _EARLY_EXIT_PHASES end as soon as the target is reached:
        # far cups get the time they need, and near cups do not leave the arm waiting.
        self._events_dt = [
            160,  # Phase 0: Move above the blue cup
            140,  # Phase 1: Approach down to the blue cup
            20,  # Phase 2: Close gripper to grasp
            _CAREFUL_LIFT_STEPS if careful else 100,  # Phase 3: Lift blue cup upward
            200,  # Phase 4: Move blue cup above the pink cup
            _CAREFUL_LOWER_STEPS if careful else 70,  # Phase 5: Lower the blue cup onto the pink cup
            25,  # Phase 6: Open the gripper with the hand held still
            80,  # Phase 7: Move up and away
        ]

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        """Record the Franka rest-pose joint state and end-effector position."""
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing_joint_names = [
            joint_name for joint_name in _FRANKA_ARM_JOINT_NAMES if joint_name not in joint_names
        ]
        if missing_joint_names:
            raise ValueError(f"Could not find required Franka joints {missing_joint_names} in joints: {joint_names}")
        self._arm_joint_ids = [joint_names.index(joint_name) for joint_name in _FRANKA_ARM_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find required body '{_EE_BODY_NAME}' in Franka bodies.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [joint_id + 6 for joint_id in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()
        self._rest_yaw_w = self._current_hand_heading_yaw_w(robot).clone()

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs have the blue cup centered over and above the pink cup."""
        offset = env.scene[_BLUE_CUP_NAME].data.root_pos_w - env.scene[_PINK_CUP_NAME].data.root_pos_w
        done = torch.all(torch.abs(offset[:, :2]) <= _SUCCESS_XY_TOLERANCE, dim=1)
        done = torch.logical_and(done, offset[:, 2] >= _SUCCESS_Z_RANGE[0])
        done = torch.logical_and(done, offset[:, 2] <= _SUCCESS_Z_RANGE[1])
        return done

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def pre_step(self, env) -> None:
        """No direct joint override is needed for the cup-stacking phases."""

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]

        blue_cup_pos_w = env.scene[_BLUE_CUP_NAME].data.root_pos_w.clone()
        pink_cup_pos_w = env.scene[_PINK_CUP_NAME].data.root_pos_w.clone()

        device = env.device
        num_envs = env.num_envs
        step = self._step_count

        if step == 0:
            if self._event == 0:
                self._initial_ee_pos_w = self._ee_pos_w(robot).clone()
                self._blue_start_z = blue_cup_pos_w[:, 2].clone()

        target_quat_w = self._gripper_down_quat_w(robot, num_envs, device, robot.data.root_quat_w.dtype)
        if self._event == 0:
            target_pos_w, gripper_cmd = self._phase_move_above_target(blue_cup_pos_w, num_envs, device)
        elif self._event == 1:
            target_pos_w, gripper_cmd = self._phase_approach_blue(blue_cup_pos_w, num_envs, device)
        elif self._event == 2:
            target_pos_w, gripper_cmd = self._phase_grasp_blue(blue_cup_pos_w, num_envs, device)
        elif self._event == 3:
            target_pos_w, gripper_cmd = self._phase_lift_blue(blue_cup_pos_w, num_envs, device)
        elif self._event == 4:
            target_pos_w, gripper_cmd = self._phase_move_above_pink(
                robot, blue_cup_pos_w, pink_cup_pos_w, num_envs, device
            )
        elif self._event == 5:
            target_pos_w, gripper_cmd = self._phase_lower_to_release(
                robot, blue_cup_pos_w, pink_cup_pos_w, num_envs, device
            )
        elif self._event == 6:
            target_pos_w, gripper_cmd = self._phase_open_in_place(robot, num_envs, device)
        else:
            target_pos_w, gripper_cmd = self._phase_lift_away(pink_cup_pos_w, num_envs, device)

        distance = torch.linalg.norm(target_pos_w - self._ee_pos_w(robot), dim=-1)
        tolerance = _CAREFUL_REACHED_TOLERANCE if self._careful and self._event == 5 else _REACHED_TOLERANCE
        reached = distance < tolerance
        if self._careful and self._event == 3:
            reached = blue_cup_pos_w[:, 2] - self._blue_start_z >= _CAREFUL_LIFT_HEIGHT
        self._target_reached = bool(reached.all().item())

        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    def disturb(self, env, actions: torch.Tensor) -> torch.Tensor:
        """The actions to execute: ``actions`` plus this episode's pushes.

        ``actions`` stays the right answer to the state the arm is in, so that is what has to be recorded.
        """
        if self._push_rng is None:
            return actions
        if not self._pushes:
            self._pushes = [self._sample_pushes() for _ in range(env.num_envs)]
        push = torch.zeros(env.num_envs, 6, device=actions.device, dtype=actions.dtype)
        for env_id, pushes in enumerate(self._pushes):
            start, steps, dx, dy = pushes.get(self._event, (0, 0, 0.0, 0.0))
            if start <= self._step_count < start + steps:
                push[env_id, 0], push[env_id, 1] = dx, dy
        if not push.any():
            return actions
        executed = actions.clone()
        executed[:, :7] += self._compute_delta_joint_pos(push, self._ee_jacobian_root(env.scene["robot"]))
        executed[:, :7] = self._clamp_arm_joint_pos(env.scene["robot"], executed[:, :7])
        return executed

    def _sample_pushes(self) -> dict[int, tuple[int, int, float, float]]:
        """One episode's pushes: phase -> (first step, number of steps, dx, dy)."""
        rng = self._push_rng
        pushes = {}
        for phase, (probability, first_step) in _PUSH_PHASES.items():
            draw, start, steps = rng.random(), rng.randint(*first_step), rng.randint(*_PUSH_STEPS)
            angle, size = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(*_PUSH_DELTA)
            if draw < probability:
                pushes[phase] = (start, steps, size * math.cos(angle), size * math.sin(angle))
        return pushes

    def _above_pink_xy(self, robot, blue_cup_pos_w, pink_cup_pos_w) -> torch.Tensor:
        """Where the hand has to be (x, y) for the blue cup, or without ``careful`` the hand, to be over the pink cup."""
        if not self._careful:
            return pink_cup_pos_w[:, :2]
        return pink_cup_pos_w[:, :2] + self._ee_pos_w(robot)[:, :2] - blue_cup_pos_w[:, :2]

    def _phase_move_above_target(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _HOVER_Z_OFFSET
        if self._initial_ee_pos_w is not None:
            denom = max(self._events_dt[0] - 1, 1)
            alpha = min(self._step_count / denom, 1.0)
            target_pos_w = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target_pos_w
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_approach_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _GRASP_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_grasp_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_move_above_pink(self, robot, blue_cup_pos_w, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, :2] = self._above_pink_xy(robot, blue_cup_pos_w, pink_cup_pos_w)
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        #target_pos_w[:, 1] += 0.01 # +y 1cm
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lower_to_release(self, robot, blue_cup_pos_w, pink_cup_pos_w, num_envs, device):
        # Lower by the distance the held cup still has to go, so that it lands without being pressed down.
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, :2] = self._above_pink_xy(robot, blue_cup_pos_w, pink_cup_pos_w)
        release_z_offset = _CAREFUL_RELEASE_Z_OFFSET if self._careful else _RELEASE_Z_OFFSET
        cup_drop = pink_cup_pos_w[:, 2] + release_z_offset - blue_cup_pos_w[:, 2]
        if self._careful:
            slow = cup_drop > -_CAREFUL_SLOW_ZONE
            cup_drop = torch.where(slow, cup_drop.clamp(min=-_CAREFUL_SLOW_DELTA), cup_drop)
        target_pos_w[:, 2] = self._ee_pos_w(robot)[:, 2] + cup_drop
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_open_in_place(self, robot, num_envs, device):
        if self._release_pos_w is None:
            self._release_pos_w = self._ee_pos_w(robot).clone()
        return self._release_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_lift_away(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        if self._careful:
            target_pos_w[:, :2] = self._release_pos_w[:, :2]
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def advance(self) -> None:
        """Advance the scripted timeline."""
        if self._episode_done:
            return

        self._step_count += 1
        early_exit = self._target_reached and (self._event in _EARLY_EXIT_PHASES or (self._careful and self._event == 3))
        if self._step_count < self._events_dt[self._event] and not early_exit:
            return

        self._event += 1
        self._step_count = 0
        if self._event >= len(self._events_dt):
            self._episode_done = True

    def reset(self) -> None:
        """Reset per-episode state while keeping setup-time Franka calibration."""
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._target_reached = False
        self._release_pos_w = None
        self._pushes = []
        self._initial_ee_pos_w = None
        self._home_start_pos = None
        self._blue_lift_target_w = None
        self._pink_above_target_w = None
        self._pink_stack_target_w = None
        self._pink_retreat_target_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None

    # ------------------------------------------------------------------
    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("CupStackingStateMachine.setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("CupStackingStateMachine.setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (_IK_DLS_LAMBDA**2) * torch.eye(
            jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
        )
        delta_joint_pos = (
            jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos

        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self, robot, num_envs: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            # The heading of the rest pose: a random start pose must not turn the grasp.
            base_yaw = self._rest_yaw_w.to(device=device, dtype=dtype)
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                *self._yaw_offset_range
            )
            self._gripper_down_yaw_w = (base_yaw + self._gripper_down_yaw_offset_w).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    def _current_hand_heading_yaw_w(self, robot) -> torch.Tensor:
        quat_w = self._ee_quat_w(robot)
        local_x = torch.zeros(quat_w.shape[0], 3, device=quat_w.device, dtype=quat_w.dtype)
        local_y = torch.zeros_like(local_x)
        local_x[:, 0] = 1.0
        local_y[:, 1] = 1.0

        hand_x_w = quat_apply(quat_w, local_x)
        hand_y_w = quat_apply(quat_w, local_y)
        yaw_from_x = torch.atan2(hand_x_w[:, 1], hand_x_w[:, 0])
        yaw_from_y = torch.atan2(hand_y_w[:, 0], -hand_y_w[:, 1])

        x_is_horizontal = torch.linalg.norm(hand_x_w[:, :2], dim=-1) > 1e-4
        return torch.where(x_is_horizontal, yaw_from_x, yaw_from_y)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count
