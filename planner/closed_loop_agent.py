"""
Closed-Loop Embodied Agent State Machine (`planner/closed_loop_agent.py`).

Implements the `OBSERVE -> PLAN -> SIM_VERIFY -> EXECUTE -> RECOVER` loop supporting
three clean ablation configurations:
    1. `Baseline-OpenLoop`    : Single-shot 3rd-person `agentview` observation + single
                                open-loop execution (no active wrist view, no SimVerify, no recovery).
    2. `Ours (w/o SimVerify)` : Active wrist-camera perception around occlusion + mid-air
                                post-impulse lever-arm correction + closed-loop anomaly recovery,
                                without parallel physics rollout verification.
    3. `Ours (Full)`          : Full closed-loop active perception + K=16 Sim-in-the-Loop
                                parallel physics candidate verification + compliant recovery.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from controllers.skill_primitives import (
    R_CANONICAL_DOWN,
    GraspPlanParams,
    get_eef_pose,
    move_eef_to_pose,
    skill_grasp_pillar,
    skill_nudge_upright_on_coaster,
    skill_place_on_coaster,
    skill_upright_in_hand,
)
from perception.active_view import ActiveViewPlanner
from perception.state_monitor import PerceivedState, VisualStateMonitor
from planner.vlm_client import VLMPlanDecision, VLMPlannerClient

StepHook = Optional[Callable[[Dict, np.ndarray, Dict], None]]


class AgentStage(str, Enum):
    OBSERVE = "OBSERVE"
    ACTIVE_PERCEPTION = "ACTIVE_PERCEPTION"
    PLAN = "PLAN"
    SIM_VERIFY = "SIM_VERIFY"
    EXECUTE = "EXECUTE"
    RECOVER = "RECOVER"
    DONE = "DONE"


@dataclass
class EpisodeExecutionLog:
    method_name: str
    suite_name: str
    success: bool
    total_env_steps: int
    had_anomaly: bool
    recovered_from_anomaly: bool
    active_perception_triggered: bool
    active_perception_sweeps: int
    recovery_triggers: int
    grasp_attempts: int
    failed_grasp_or_place_attempts: int
    sim_verify_calls: int
    sim_candidates_evaluated: int
    sim_invalid_candidates_rejected: int
    avg_plan_latency_ms: float
    avg_sim_verify_latency_ms: float
    final_xy_err_m: float
    final_tilt_deg: float
    stage_trace: List[str] = field(default_factory=list)


class ClosedLoopAgent:
    """Unified closed-loop manipulation agent for OpenLoop, Ours (w/o SimVerify), and Ours (Full)."""

    def __init__(
        self,
        ablation_mode: str = "ours_full",  # "open_loop" | "ours_no_sim" | "ours_full"
        vlm_client: Optional[VLMPlannerClient] = None,
        sim_verifier: Optional[Any] = None,
        max_recoveries: int = 2,
        seed: int = 42,
    ):
        if ablation_mode not in ("open_loop", "ours_no_sim", "ours_full"):
            raise ValueError(f"Unknown ablation_mode '{ablation_mode}'")

        self.ablation_mode = ablation_mode
        self.use_active_perception = ablation_mode != "open_loop"
        self.use_wrist_sensor = ablation_mode != "open_loop"
        self.enable_in_hand_correction = ablation_mode != "open_loop"
        self.enable_recovery = ablation_mode != "open_loop"
        self.sim_verifier = sim_verifier if ablation_mode == "ours_full" else None
        self.max_recoveries = max_recoveries if self.enable_recovery else 0

        self.monitor = VisualStateMonitor(seed=seed)
        self.active_planner = ActiveViewPlanner()
        self.vlm = vlm_client or VLMPlannerClient(mode="mock")

    @property
    def display_name(self) -> str:
        if self.ablation_mode == "open_loop":
            return "Baseline-OpenLoop"
        if self.ablation_mode == "ours_no_sim":
            return "Ours (w/o SimVerify)"
        return "Ours (Full)"

    def run_episode(self, env, obs: Dict, step_hook: StepHook = None) -> EpisodeExecutionLog:
        stage_trace: List[str] = []
        plan_latencies: List[float] = []
        sim_latencies: List[float] = []

        active_triggered = False
        active_sweeps = 0
        recovery_triggers = 0
        grasp_attempts = 0
        failed_attempts = 0
        sim_calls = 0
        sim_total_cands = 0
        sim_rejected_cands = 0

        # Track whether episode encountered an initial or runtime anomaly (occlusion, tilt >=10 deg, impulse, or slip)
        init_gt_metrics = env.get_task_metrics()
        had_anomaly = bool(
            env.episode_params.get("occluder_enabled", False)
            or init_gt_metrics["tilt_deg"] >= 10.0
        )

        active_sweep_done = False
        last_known_pos: Optional[np.ndarray] = None
        cached_coaster_pos: Optional[np.ndarray] = None
        current_obs = obs

        max_cycles = 1 + self.max_recoveries
        for cycle_idx in range(max_cycles):
            if getattr(env, "done", False):
                break

            # ==================== 1. OBSERVE ====================
            stage_trace.append(AgentStage.OBSERVE.value)
            state = self.monitor.observe(
                env,
                current_obs,
                use_wrist_cam=self.use_wrist_sensor,
            )
            if cached_coaster_pos is None:
                cached_coaster_pos = state.est_coaster_pos.copy()
            else:
                state.est_coaster_pos = cached_coaster_pos.copy()
                xy_c = float(np.linalg.norm(state.est_pillar_pos[:2] - cached_coaster_pos[:2]))
                bot_p = state.est_pillar_pos - state.est_half_size[2] * state.est_pillar_axis
                state.on_target_coaster = (
                    state.pose_confident
                    and (xy_c < self.monitor.coaster_xy_tol_m)
                    and (abs(bot_p[2] - cached_coaster_pos[2]) < 0.018)
                )
                state.task_visually_complete = bool(
                    state.on_target_coaster
                    and (not state.tilt_anomaly)
                    and (not state.grasp_holding_object)
                    and state.gripper_width_m > 0.045
                )
            if state.agentview_occluded or state.tilt_anomaly:
                had_anomaly = True
            if state.pose_confident:
                last_known_pos = state.est_pillar_pos.copy()

            if state.task_visually_complete and env.get_task_metrics()["success"]:
                stage_trace.append(AgentStage.DONE.value)
                break

            # ==================== 2. PLAN (System 2 VLM) ====================
            stage_trace.append(AgentStage.PLAN.value)
            decision: VLMPlanDecision = self.vlm.plan(
                state=state,
                obs=current_obs,
                active_sweep_done=active_sweep_done,
                recovery_attempt=recovery_triggers,
                allow_active_observe=self.use_active_perception,
            )
            plan_latencies.append(decision.latency_ms)

            # If VLM requests ACTIVE_OBSERVE, move wrist camera around occluder & re-plan!
            if decision.action_primitive == "ACTIVE_OBSERVE" and self.use_active_perception:
                stage_trace.append(AgentStage.ACTIVE_PERCEPTION.value)
                active_triggered = True
                active_sweeps += 1
                state, current_obs, _ = self.active_planner.execute_active_reobservation(
                    env=env,
                    monitor=self.monitor,
                    initial_obs=current_obs,
                    anchor_pos=last_known_pos,
                    max_views=2,
                    step_hook=step_hook,
                )
                if cached_coaster_pos is not None:
                    state.est_coaster_pos = cached_coaster_pos.copy()
                active_sweep_done = True
                if state.pose_confident:
                    last_known_pos = state.est_pillar_pos.copy()

                # Re-query System 2 with the newly fused multi-view 3D state
                stage_trace.append(AgentStage.PLAN.value)
                decision = self.vlm.plan(
                    state=state,
                    obs=current_obs,
                    active_sweep_done=True,
                    recovery_attempt=recovery_triggers,
                    allow_active_observe=False,
                )
                plan_latencies.append(decision.latency_ms)

            if decision.action_primitive == "COMPLETE":
                stage_trace.append(AgentStage.DONE.value)
                break

            # ==================== 3. EXECUTE NUDGE OR GRASP ====================
            if decision.action_primitive == "NUDGE_UPRIGHT" and self.enable_recovery:
                stage_trace.append(AgentStage.EXECUTE.value)
                current_obs, _ = skill_nudge_upright_on_coaster(
                    env=env,
                    est_pillar_pos=state.est_pillar_pos,
                    est_pillar_axis_world=state.est_pillar_axis,
                    est_half_height=float(state.est_half_size[2]),
                    est_half_width=float(state.est_half_size[0]),
                    step_hook=step_hook,
                )
            else:
                # Build nominal GraspPlanParams from System 2 + perceived geometry
                if self.ablation_mode == "open_loop":
                    # Open-loop baseline executes naive single-pass top-down pick & place from initial agentview
                    nominal_params = GraspPlanParams(
                        est_pillar_pos=state.est_pillar_pos.copy(),
                        est_tilt_deg=0.0,
                        est_azimuth_rad=0.0,
                        est_half_height=float(state.est_half_size[2]),
                        est_half_width=float(state.est_half_size[0]),
                        align_ratio=0.0,
                        axial_offset=0.008,
                        squeeze_steps=11,
                        lift_clearance=0.22,
                    )
                else:
                    nominal_params = GraspPlanParams(
                        est_pillar_pos=state.est_pillar_pos.copy(),
                        est_tilt_deg=float(state.est_tilt_deg),
                        est_azimuth_rad=float(state.est_azimuth_rad),
                        est_half_height=float(state.est_half_size[2]),
                        est_half_width=float(state.est_half_size[0]),
                        align_ratio=decision.recommended_align_ratio,
                        axial_offset=decision.recommended_axial_offset,
                        yaw_offset_rad=decision.recommended_yaw_offset_rad,
                        squeeze_steps=12,
                        lift_clearance=0.23,
                    )

                # ==================== 3a. SIM_VERIFY (Phase 4 Hook) ====================
                chosen_params = nominal_params
                if self.sim_verifier is not None:
                    stage_trace.append(AgentStage.SIM_VERIFY.value)
                    t_sv = time.perf_counter()
                    sv_result = self.sim_verifier.verify_and_select(
                        env=env,
                        nominal_params=nominal_params,
                        perceived_state=state,
                    )
                    sim_ms = (time.perf_counter() - t_sv) * 1000.0
                    sim_latencies.append(sim_ms)
                    chosen_params = sv_result["best_params"]
                    sim_calls += 1
                    sim_total_cands += int(sv_result["num_candidates"])
                    sim_rejected_cands += int(sv_result["num_rejected"])

                # ==================== 3b. EXECUTE GRASP & PLACE ====================
                stage_trace.append(AgentStage.EXECUTE.value)
                grasp_attempts += 1
                current_obs, _ = self._execute_grasp_upright_place_sequence(
                    env=env,
                    params=chosen_params,
                    coaster_pos=state.est_coaster_pos,
                    step_hook=step_hook,
                )

            if env.get_task_metrics()["impulse_triggered"]:
                had_anomaly = True

            # ==================== 4. POST-EXECUTION VERIFY & RECOVER ====================
            if not self.enable_recovery:
                # Open-loop agent finishes after its single execution pass
                stage_trace.append(AgentStage.DONE.value)
                if not env.get_task_metrics()["success"]:
                    failed_attempts += 1
                break

            # Settle 4 frames under gravity to confirm placed pillar doesn't wobble & tip
            cur_p, cur_r = get_eef_pose(env)
            for _ in range(4):
                if getattr(env, "done", False):
                    break
                current_obs, _ = move_eef_to_pose(
                    env, cur_p, cur_r, gripper_cmd=-1.0, max_steps=1, fixed_steps=True, step_hook=step_hook
                )

            post_state = self.monitor.observe(env, current_obs, use_wrist_cam=True)
            if cached_coaster_pos is not None:
                xy_c = float(np.linalg.norm(post_state.est_pillar_pos[:2] - cached_coaster_pos[:2]))
                bot_p = post_state.est_pillar_pos - post_state.est_half_size[2] * post_state.est_pillar_axis
                post_state.on_target_coaster = (
                    post_state.pose_confident
                    and (xy_c < self.monitor.coaster_xy_tol_m)
                    and (abs(bot_p[2] - cached_coaster_pos[2]) < 0.018)
                )
                post_state.task_visually_complete = bool(
                    post_state.on_target_coaster
                    and (not post_state.tilt_anomaly)
                    and (not post_state.grasp_holding_object)
                    and post_state.gripper_width_m > 0.045
                )
            if post_state.pose_confident:
                last_known_pos = post_state.est_pillar_pos.copy()

            if post_state.task_visually_complete and env.get_task_metrics()["success"]:
                stage_trace.append(AgentStage.DONE.value)
                break

            # Anomaly detected after execution! Trigger RECOVER if budget remains
            failed_attempts += 1
            had_anomaly = True
            if cycle_idx < max_cycles - 1 and not getattr(env, "done", False):
                stage_trace.append(AgentStage.RECOVER.value)
                recovery_triggers += 1
                active_sweep_done = False  # allow fresh active wrist stereo sweep before re-grasping

        final_metrics = env.get_task_metrics()
        ep_success = bool(final_metrics["success"])

        return EpisodeExecutionLog(
            method_name=self.display_name,
            suite_name=env.suite_name,
            success=ep_success,
            total_env_steps=int(getattr(env, "timestep", 0)),
            had_anomaly=had_anomaly,
            recovered_from_anomaly=bool(had_anomaly and ep_success),
            active_perception_triggered=active_triggered,
            active_perception_sweeps=active_sweeps,
            recovery_triggers=recovery_triggers,
            grasp_attempts=grasp_attempts,
            failed_grasp_or_place_attempts=failed_attempts,
            sim_verify_calls=sim_calls,
            sim_candidates_evaluated=sim_total_cands,
            sim_invalid_candidates_rejected=sim_rejected_cands,
            avg_plan_latency_ms=round(float(np.mean(plan_latencies)), 3) if plan_latencies else 0.0,
            avg_sim_verify_latency_ms=round(float(np.mean(sim_latencies)), 2) if sim_latencies else 0.0,
            final_xy_err_m=float(final_metrics["xy_dist_to_target"]),
            final_tilt_deg=float(final_metrics["tilt_deg"]),
            stage_trace=stage_trace,
        )

    def _execute_grasp_upright_place_sequence(
        self,
        env,
        params: GraspPlanParams,
        coaster_pos: np.ndarray,
        step_hook: StepHook = None,
    ):
        table_z = float(env.table_offset[2])
        from controllers.skill_primitives import estimate_pillar_axis_from_angles

        p_axis_init = estimate_pillar_axis_from_angles(params.est_tilt_deg, params.est_azimuth_rad)
        obs, grasp_info = skill_grasp_pillar(env, params, fixed_cadence=False, step_hook=step_hook)

        # Proprioceptive slip check: if jaws closed completely (< 1.2 cm), object slipped out!
        gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
        jaw_width = float(abs(gq[0] - gq[1]))
        if self.enable_in_hand_correction and jaw_width < 0.012:
            cur_p, _ = get_eef_pose(env)
            safe_p = np.array([cur_p[0], cur_p[1], max(cur_p[2], table_z + 0.18)], dtype=np.float64)
            obs, info = move_eef_to_pose(
                env, safe_p, R_CANONICAL_DOWN, gripper_cmd=-1.0, max_steps=8, step_hook=step_hook
            )
            return obs, info

        if not self.enable_in_hand_correction:
            # Open-loop baseline transports & places directly without SE(3) in-hand tilt reorientation
            _, cur_rot = get_eef_pose(env)
            return skill_place_on_coaster(
                env,
                target_coaster_pos=coaster_pos,
                est_half_height=params.est_half_height,
                eef_to_pillar_center_z=params.axial_offset,
                place_xy_offset=params.place_xy_offset,
                target_rot=cur_rot,
                fixed_cadence=False,
                step_hook=step_hook,
            )

        # Compute SE(3) local grasp transform (u_local, d_local) captured at jaw clamp
        clamp_pos = grasp_info.get("clamp_eef_pos", params.est_pillar_pos)
        clamp_rot = grasp_info.get("clamp_eef_rot", get_eef_pose(env)[1])
        u_local = clamp_rot.T @ p_axis_init
        d_local = clamp_rot.T @ (params.est_pillar_pos - clamp_pos)

        # Transport horizontally to hover zone above emerald coaster
        _, cur_rot = get_eef_pose(env)
        hover_coaster = np.array([coaster_pos[0], coaster_pos[1], table_z + 0.23], dtype=np.float64)
        obs, _ = move_eef_to_pose(
            env,
            target_pos=hover_coaster,
            target_rot=cur_rot,
            gripper_cmd=+1.0,
            max_steps=22,
            pos_tol=0.007,
            ori_tol_rad=0.05,
            step_hook=step_hook,
        )

        # Reorient grasped pillar in-hand to 0-deg world vertical via SE(3) local axis propagation
        _, cur_rot = get_eef_pose(env)
        pred_pillar_axis_world = cur_rot @ u_local
        pred_tilt_deg = float(np.rad2deg(np.arccos(np.clip(pred_pillar_axis_world[2], -1.0, 1.0))))
        if pred_tilt_deg > 2.0:
            obs, _ = skill_upright_in_hand(
                env,
                est_pillar_axis_world=pred_pillar_axis_world,
                hold_pos=hover_coaster,
                max_steps=26,
                fixed_cadence=False,
                step_hook=step_hook,
            )

        _, upright_eef_rot = get_eef_pose(env)
        gq2 = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
        if float(abs(gq2[0] - gq2[1])) < 0.012:
            obs, info = move_eef_to_pose(
                env, hover_coaster, R_CANONICAL_DOWN, gripper_cmd=-1.0, max_steps=6, step_hook=step_hook
            )
            return obs, info

        # Exact SE(3) rigid-body lever-arm compensation after upright rotation!
        delta_p_world = upright_eef_rot @ d_local
        comp_xy = (
            float(-delta_p_world[0] + params.place_xy_offset[0]),
            float(-delta_p_world[1] + params.place_xy_offset[1]),
        )
        eef_to_center_z = float(-delta_p_world[2])

        return skill_place_on_coaster(
            env,
            target_coaster_pos=coaster_pos,
            est_half_height=params.est_half_height,
            eef_to_pillar_center_z=eef_to_center_z,
            place_xy_offset=comp_xy,
            target_rot=upright_eef_rot,
            fixed_cadence=False,
            step_hook=step_hook,
        )
