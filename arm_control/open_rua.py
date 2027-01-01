"""Expose DeepArm simulation capabilities as an Open-RUA EnvironmentService."""

from __future__ import annotations

import argparse
import math
import os
import threading
import time
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from fastapi import Body
from pydantic import BaseModel, Field, FiniteFloat

from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.services.environment.contracts import (
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    JointCommand,
    JointTarget,
    NativeCommand,
    Pose,
    PoseCommand,
    StepReceipt,
)
from uni_robot_agent.services.environment.routes import build_router
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation
from uni_robot_agent.services.hosting import create_app, serve

from .capabilities import ARM_IDS, GRIPPER_ID, ArmCapabilities
from .joint_reference import OPEN_RUA_MUJOCO_ACCELERATION
from .kinematics import ARM_JOINT_NAMES, TOOL_FRAME, URDF_PATH, DeepArmKinematics
from .mujoco_arm import create_sim_arm
from .protocol import ARM_MOTOR_LIMITS
from .safety import JointLimit, default_limits
from .sim_arm import SimArm

GRIPPER_SPEEDUP = 4.0
CONTROL_HZ = 100.0
POSE_POSITION_TOL_M = 0.003
POSE_ORIENTATION_TOL_RAD = 0.02
STOP_VELOCITY_TOL_RAD_S = 0.01
STOP_POSITION_TOL_RAD = 0.025
STOP_WINDOW_TICKS = 15


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _mat_to_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    r = np.asarray(rot, dtype=float)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / norm, x / norm, y / norm, z / norm)


def _wxyz_to_mat(quat: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    n = math.hypot(w, x, y, z)
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError("Expected a finite nonzero pose quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def _build_simulation() -> tuple[SimArm, DeepArmKinematics, ArmCapabilities]:
    limits = default_limits(ARM_IDS)
    kin = DeepArmKinematics(
        URDF_PATH,
        target_frame_name=TOOL_FRAME,
        joint_names=ARM_JOINT_NAMES,
        soft_limits={name: (lim.pos_min, lim.pos_max) for name, lim in zip(ARM_JOINT_NAMES, limits)},
    )
    for name, lim in zip(ARM_JOINT_NAMES, limits):
        lim.pos_min, lim.pos_max = kin.limits[name]
    lo, hi = ARM_MOTOR_LIMITS[GRIPPER_ID]
    limits.append(JointLimit(
        GRIPPER_ID,
        "gripper",
        lo,
        hi,
        max_step=0.02 * GRIPPER_SPEEDUP,
        max_vel=0.5 * GRIPPER_SPEEDUP,
        relative_window=False,
        multi_turn=False,
    ))
    sim = create_sim_arm(limits, loop_hz=CONTROL_HZ, stepped=True,
                         reference_acceleration=OPEN_RUA_MUJOCO_ACCELERATION)
    caps = ArmCapabilities(sim, kin)
    try:
        sim.enable(kd=4.0 if sim.engine == "mujoco" else 1.0, settle=0.0, verbose=False)
        if not all(row["feedback_valid"] for row in caps.joint_status()["joints"]):
            raise RuntimeError("DeepArm simulation did not publish valid initial feedback")
    except BaseException:
        sim.disable()
        raise
    return sim, kin, caps


class DeepArmEnvironmentBackend:
    """Open-RUA EnvironmentBackend backed by DeepArm ArmCapabilities + SimArm."""

    def __init__(
        self,
        *,
        task: str = "reach_target",
        max_episode_steps: int = 100,
        step_settle_s: float = 0.25,
        episode_id: str | None = None,
    ) -> None:
        if not math.isfinite(step_settle_s) or not 1 / CONTROL_HZ <= step_settle_s <= 5.0:
            raise ValueError("Simulation step duration must be between 0.01 and 5 seconds")
        if type(max_episode_steps) is not int or max_episode_steps < 1:
            raise ValueError("max_episode_steps must be a positive integer")
        self.task = task
        self.episode_id = episode_id or uuid4().hex
        self._step_ticks = round(step_settle_s * CONTROL_HZ)
        self._lock = threading.RLock()
        self._state_version = 0
        self._native_steps = 0
        self._ended = False
        self._finish_info: dict[str, Any] | None = None
        self._last_pose_solution = None
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name="arm",
                    control_frame=TOOL_FRAME,
                    grasp_site_description=(
                        "DeepArm 5-DoF wrist tool_tcp (metres in base_link; "
                        "gripper ID6 opening 0=closed..1=open)"
                    ),
                    rotation_radius_m=0.15,
                    joint_names=list(ARM_JOINT_NAMES),
                    joint_tracking_tolerance_rad=0.05,
                    control=ArmControlCapabilities(
                        commands=["joints", "pose"],
                        pose_solver="dls",
                        rotation_reference="measured",
                        gripper="continuous",
                        joint_preview=True,
                    ),
                )
            ],
            cameras=[
                CameraDescription(
                    name="front",
                    role="scene",
                    has_depth=False,
                    has_calibration=False,
                )
            ],
            control_frequency_hz=CONTROL_HZ / self._step_ticks,
            max_episode_steps=max_episode_steps,
            observation_interval_steps=1,
            metadata={
                "physical_hardware": False,
                "simulation_clock": "stepped",
                "pose_constraint": "position_and_orientation_on_reachable_5dof_poses",
                "instruction": task,
                "finish_statuses": ["success", "failure", "give_up"],
                "normalized_opening_tolerance": 0.08,
                "motion_profiles": {
                    "standard": {"max_step_m": 0.04, "position_tolerance_m": 0.02, "orientation_tolerance_rad": 0.1},
                    "approach": {"max_step_m": 0.04, "position_tolerance_m": 0.015, "orientation_tolerance_rad": 0.05},
                    "precision": {"max_step_m": 0.01, "position_tolerance_m": 0.005, "orientation_tolerance_rad": 0.05},
                },
            },
        )
        self.sim, self.kinematics, self.capabilities = _build_simulation()
        self._settled_ticks = 0
        self._previous_settled_sample = self._at_rest_at_goal()
        self.description.metadata["simulation_engine"] = self.sim.engine
        self.description.metadata["stop_window_s"] = STOP_WINDOW_TICKS / CONTROL_HZ
        self._render_mesh = self.sim.engine == "mujoco" and bool(
            os.getenv("DISPLAY") or os.getenv("MUJOCO_GL") in {"egl", "osmesa"} or os.name == "nt")
        self.description.metadata["observation_rendering"] = "mujoco_mesh" if self._render_mesh else "schematic"

    def joint_status(self, joint_ids=None):
        with self._lock:
            return self.capabilities.joint_status(joint_ids)

    def _gripper_to_opening(self, pos_rad: float) -> float:
        lim = self.sim.limiter.limit_of(GRIPPER_ID)
        span = lim.pos_max - lim.pos_min
        return _clamp01(1.0 - (float(pos_rad) - lim.pos_min) / span)

    def _opening_to_gripper(self, opening: float) -> float:
        lim = self.sim.limiter.limit_of(GRIPPER_ID)
        span = lim.pos_max - lim.pos_min
        return float(lim.pos_min + (1.0 - _clamp01(opening)) * span)

    def read_state(self) -> EnvironmentState:
        with self._lock:
            status = self.capabilities.joint_status()
            if not status.get("ok"):
                raise RuntimeError(f"Joint status unavailable: {status}")
            rows = status["joints"]
            if len(rows) != 6 or any(not row["feedback_valid"] or row["position_rad"] is None for row in rows):
                raise RuntimeError("DeepArm feedback missing or stale")
            joints = [float(row["position_rad"]) for row in rows[:5]]
            fk = self.capabilities.forward_kinematics(joints)
            if not fk.get("ok"):
                raise RuntimeError(f"Forward kinematics failed: {fk}")
            mat = np.asarray(fk["pose"], dtype=float)
            pose = Pose(
                position=(float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3])),
                quaternion=_mat_to_wxyz(mat[:3, :3]),
            )
            grip_row = rows[5]
            tgt = grip_row["target_rad"] if grip_row["target_rad"] is not None else grip_row["position_rad"]
            arm_state = ArmState(
                control_pose=pose,
                joints=joints,
                gripper=self._gripper_to_opening(grip_row["position_rad"]),
                gripper_command=self._gripper_to_opening(tgt),
                metadata={
                    "gripper_opening_measured": True,
                    "joint_status": rows,
                },
            )
            return EnvironmentState(
                arms={"arm": arm_state},
                state_version=self._state_version,
                native_steps=self._native_steps,
                ended=self._ended,
                metadata={"synthetic": True, "simulation_engine": self.sim.engine,
                          **self._motion_evidence()},
            )

    def _at_rest_at_goal(self) -> bool:
        rows = self.capabilities.joint_status()["joints"]
        for row in rows:
            target = row["target_rad"]
            applied = self.sim.limiter.last_command(row["id"])
            if (not row["feedback_valid"] or row["velocity_rad_s"] is None
                    or abs(row["velocity_rad_s"]) > STOP_VELOCITY_TOL_RAD_S
                    or target is None or applied is None or abs(applied - target) > 1e-9
                    or abs(row["position_rad"] - target) > STOP_POSITION_TOL_RAD):
                return False
        return True

    def _sample_settling(self) -> None:
        settled = self._at_rest_at_goal()
        self._settled_ticks = self._settled_ticks + 1 if settled and self._previous_settled_sample else 0
        self._previous_settled_sample = settled

    def _motion_evidence(self) -> dict:
        return {"settled_duration_s": self._settled_ticks / CONTROL_HZ,
                "stop_confirmed": True if self._settled_ticks >= STOP_WINDOW_TICKS else None}

    def _commit_and_advance(self, pairs: list[tuple[int, float]], *, extra_diag: dict[str, Any] | None = None) -> StepReceipt:
        with self._lock:
            if self._ended:
                return StepReceipt(
                    accepted=False,
                    state=self.read_state(),
                    diagnostics={"reason": "native_end"},
                    execution_outcome="none",
                )
            old_goals = self.sim.get_target()
            receipt = self.capabilities.joint_command(pairs)
            if not receipt.get("accepted"):
                return StepReceipt(
                    accepted=False,
                    state=self.read_state(),
                    diagnostics={"reason": receipt.get("code", "rejected"), **receipt},
                    execution_outcome="none",
                )
            goals = self.sim.get_target()
            if any(goals[mid] != old_goals[mid] for mid in ARM_IDS):
                self._last_pose_solution = None
            if goals != old_goals:
                self._settled_ticks = 0
                self._previous_settled_sample = self._at_rest_at_goal()
            self.sim.advance(self._step_ticks, after_tick=self._sample_settling)
            self._native_steps += 1
            self._state_version += 1
            if self._native_steps >= self.description.max_episode_steps:
                self._ended = True
            state = self.read_state()
            evidence = self._motion_evidence()
            return StepReceipt(
                accepted=True,
                state=state,
                diagnostics={"command_receipt": receipt, **(extra_diag or {}), **evidence},
                execution_outcome=None,
                stop_confirmed=evidence["stop_confirmed"],
            )

    def step_joints(self, command: JointCommand) -> StepReceipt:
        if set(command.arms) != {"arm"}:
            return StepReceipt(
                accepted=False,
                state=self.read_state(),
                diagnostics={"reason": "unknown_arm"},
                execution_outcome="none",
            )
        target = command.arms["arm"]
        if len(target.joints) != 5:
            return StepReceipt(
                accepted=False,
                state=self.read_state(),
                diagnostics={"reason": "invalid_joint_count", "expected": 5, "received": len(target.joints)},
                execution_outcome="none",
            )
        pairs = [(mid, float(angle)) for mid, angle in zip(ARM_IDS, target.joints)]
        pairs.append((GRIPPER_ID, self._opening_to_gripper(target.gripper)))
        return self._commit_and_advance(pairs)

    def step_native(self, command: NativeCommand) -> StepReceipt:
        values = list(command.values)
        if not values or len(values) % 2 != 0:
            return StepReceipt(
                accepted=False,
                state=self.read_state(),
                diagnostics={"reason": "INVALID_NATIVE_BATCH"},
                execution_outcome="none",
            )
        pairs: list[tuple[int, float]] = []
        for idx in range(0, len(values), 2):
            raw_id, pos = values[idx], values[idx + 1]
            if not math.isfinite(raw_id) or abs(raw_id - round(raw_id)) > 1e-9:
                return StepReceipt(
                    accepted=False,
                    state=self.read_state(),
                    diagnostics={"reason": "UNKNOWN_JOINT"},
                    execution_outcome="none",
                )
            pairs.append((int(round(raw_id)), float(pos)))
        return self._commit_and_advance(pairs)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if set(command.arms) != {"arm"}:
            return StepReceipt(
                accepted=False,
                state=self.read_state(),
                diagnostics={"reason": "unknown_arm"},
                execution_outcome="none",
            )
        target = command.arms["arm"]
        if isinstance(target, JointTarget):
            return self.step_joints(JointCommand(arms={"arm": target}))
        with self._lock:
            # Re-solving the same pose from a moving measured seed can return
            # a different solution inside tolerance and restart the trajectory.
            key = (target.pose.position, target.pose.quaternion)
            cached = self._last_pose_solution
            if cached is not None and key == cached[0]:
                _, angles, ik = cached
            else:
                state = self.read_state()
                seed = state.arms["arm"].joints
                mat = np.eye(4, dtype=float)
                try:
                    mat[:3, :3] = _wxyz_to_mat(target.pose.quaternion)
                except ValueError:
                    return StepReceipt(accepted=False, state=state,
                                       diagnostics={"reason": "INVALID_ORIENTATION"},
                                       execution_outcome="none")
                mat[:3, 3] = np.asarray(target.pose.position, dtype=float)
                result = self.kinematics.solve_ik(np.degrees(seed), mat, orientation_weight=0.5,
                                                  position_tolerance=POSE_POSITION_TOL_M)
                ik = {"position_error_m": result.position_error_m,
                      "orientation_error_rad": result.orientation_error_rad}
                if not result.converged or not result.orientation_error_rad <= POSE_ORIENTATION_TOL_RAD:
                    return StepReceipt(
                        accepted=False,
                        state=state,
                        diagnostics={"reason": "ik_failed", "arm": "arm", "ik": ik},
                        execution_outcome="none",
                    )
                angles = tuple(float(angle) for angle in np.radians(result.joint_positions_deg))
            pairs = list(zip(ARM_IDS, angles))
            pairs.append((GRIPPER_ID, self._opening_to_gripper(target.gripper)))
            receipt = self._commit_and_advance(pairs, extra_diag={"ik": ik})
            if receipt.accepted:
                self._last_pose_solution = (key, angles, ik)
            return receipt

    def validate_commands(self, commands: list[Any], mode: str) -> None:
        return None

    def preview_joints(self, commands: list[JointCommand]) -> dict[str, Any]:
        previews = []
        for cmd in commands:
            if set(cmd.arms) != {"arm"} or len(cmd.arms["arm"].joints) != 5:
                raise ValueError("DeepArm preview expects 5 arm joint radians for 'arm'")
            target = cmd.arms["arm"]
            pairs = [*zip(ARM_IDS, target.joints), (GRIPPER_ID, self._opening_to_gripper(target.gripper))]
            for mid, angle in pairs:
                if not self.sim.position_target_within_limits(mid, angle):
                    raise ValueError(f"JOINT_LIMIT: ID{mid} target is outside its allowed interval")
            fk = self.capabilities.forward_kinematics(target.joints)
            if not fk.get("ok"):
                raise ValueError(str(fk))
            previews.append(fk)
        return {"previews": previews, "interpretation": "Joint limits and endpoint FK only; no collision or path validation."}

    def _render_scene(self, state: EnvironmentState) -> np.ndarray:
        if self._render_mesh:
            return self.sim.render_rgb()
        canvas = np.full((480, 640, 3), (244, 246, 250), dtype=np.uint8)
        joints = state.arms["arm"].joints
        transforms = self.kinematics.link_transforms(np.degrees(joints))
        points = [np.zeros(3)]
        for name in ("first_Link", "second_Link", "third_Link", "fourth_Link", "fifth_Link", TOOL_FRAME):
            if name in transforms:
                points.append(np.asarray(transforms[name][:3, 3], dtype=float))
        pts = np.asarray(points, dtype=float)

        # Left pane: top-down X-Y view; right pane: side X-Z view
        cv2.line(canvas, (320, 48), (320, 444), (210, 214, 222), 1)

        def draw_pane(ox: int, oy: int, scale: float, u_idx: int, v_idx: int, flip_v: bool, title: str):
            cv2.putText(canvas, title, (ox - 125, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 48, 60), 1, cv2.LINE_AA)
            cv2.circle(canvas, (ox, oy), 4, (80, 90, 105), -1)
            proj = []
            for p in pts:
                px = int(round(ox + p[u_idx] * scale))
                py = int(round(oy + (-p[v_idx] if flip_v else p[v_idx]) * scale))
                proj.append((px, py))
            for a, b in zip(proj, proj[1:]):
                cv2.line(canvas, a, b, (41, 82, 240), 4, cv2.LINE_AA)
            for p in proj[:-1]:
                cv2.circle(canvas, p, 5, (30, 42, 68), -1, cv2.LINE_AA)
            tcp = proj[-1]
            grip_color = (26, 152, 80) if state.arms["arm"].gripper > 0.5 else (215, 78, 36)
            cv2.circle(canvas, tcp, 7, grip_color, -1, cv2.LINE_AA)

        draw_pane(160, 250, 280.0, 0, 1, True, "TOP VIEW (X-Y, base_link)")
        draw_pane(480, 360, 360.0, 0, 2, True, "SIDE VIEW (X-Z, base_link)")

        p = state.arms["arm"].control_pose.position
        header = (
            f"DeepArm {self.sim.engine} | ver={state.state_version} step={state.native_steps} "
            f"| tcp=({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})m | grip={state.arms['arm'].gripper:.2f}"
        )
        cv2.putText(canvas, header, (16, 466), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (35, 45, 58), 1, cv2.LINE_AA)
        return canvas

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        with self._lock:
            state = self.read_state()
            selected = ["front"] if cameras is None else list(cameras)
            if set(selected) - {"front"}:
                raise KeyError(f"Unknown camera(s): {selected}")
            frames = {"front": CameraFrame(rgb=self._render_scene(state))} if selected else {}
            return CapturedObservation(
                episode_id=self.episode_id,
                state_version=state.state_version,
                captured_at=time.time(),
                state=state.model_dump(mode="json"),
                cameras=frames,
                terminated=state.ended,
                truncated=False,
            )

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._ended = True
            self._finish_info = {
                "finished": True,
                "reason": reason,
                "status": status,
                "task_success": None,  # There is no independent task evaluator for this episode.
                "native_steps": self._native_steps,
                "state_version": self._state_version,
            }
            self.close()
            return dict(self._finish_info)

    def close(self) -> None:
        with self._lock:
            if self.sim.is_enabled or self.sim.is_running:
                self.sim.disable()


class _StatusQuery(BaseModel, extra="forbid"):
    joint_ids: list[int] | None = None


class _FkQuery(BaseModel, extra="forbid"):
    joint_angles_rad: list[FiniteFloat] = Field(min_length=5, max_length=5)


class _IkQuery(BaseModel, extra="forbid"):
    pose: list[list[FiniteFloat]] = Field(min_length=4, max_length=4)
    seed_rad: list[FiniteFloat] = Field(min_length=5, max_length=5)
    require_orientation: bool = False


def create_deeparm_service(
    *,
    task: str = "reach_target",
    max_episode_steps: int = 100,
    step_settle_s: float = 0.25,
    episode_id: str | None = None,
) -> tuple[EnvironmentService, DeepArmEnvironmentBackend]:
    backend = DeepArmEnvironmentBackend(
        task=task,
        max_episode_steps=max_episode_steps,
        step_settle_s=step_settle_s,
        episode_id=episode_id,
    )
    artifacts = None
    try:
        info = EpisodeInfo(
            episode_id=backend.episode_id,
            task=task,
            environment=backend.description,
            capabilities=["joints", "pose", "atomic_kinematics"],
            integration="deeparm",
            metadata={"task": task, "verification": "simulated"},
        )
        artifacts = ArtifactStore()
        service = EnvironmentService(backend, info, artifacts)
        service.initialize()
    except BaseException:
        try:
            backend.close()
        finally:
            if artifacts is not None:
                artifacts.close()
        raise
    return service, backend


def create_deeparm_app(
    *,
    task: str = "reach_target",
    max_episode_steps: int = 100,
    step_settle_s: float = 0.25,
    episode_id: str | None = None,
):
    service, backend = create_deeparm_service(
        task=task,
        max_episode_steps=max_episode_steps,
        step_settle_s=step_settle_s,
        episode_id=episode_id,
    )
    app = create_app(build_router(service), on_close=service.close)

    @app.post("/atomic/joint_status")
    def atomic_joint_status(body: _StatusQuery = Body(default_factory=_StatusQuery)):
        return backend.joint_status(body.joint_ids)

    @app.post("/atomic/fk")
    def atomic_fk(body: _FkQuery):
        return backend.capabilities.forward_kinematics(body.joint_angles_rad)

    @app.post("/atomic/ik")
    def atomic_ik(body: _IkQuery):
        return backend.capabilities.inverse_kinematics(
            body.pose, body.seed_rad, body.require_orientation,
        )

    return app, backend


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18760)
    parser.add_argument("--task", default="reach_target")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--settle-s", type=float, default=0.25, help="Simulated seconds advanced per step")
    args = parser.parse_args(argv)
    app, backend = create_deeparm_app(
        task=args.task,
        max_episode_steps=args.max_steps,
        step_settle_s=args.settle_s,
    )
    print(f"DeepArm Open-RUA environment listening on http://{args.host}:{args.port}", flush=True)
    try:
        serve(app, host=args.host, port=args.port)
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
