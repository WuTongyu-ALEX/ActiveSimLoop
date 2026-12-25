"""
Sim-in-the-Loop Parallel Physics Rollout Verifier (`sim_verifier/rollout_verifier.py`).

Core Innovation Module of ActiveSimLoop:
    Before executing a high-level grasp/recovery plan in the real environment,
    synchronizes the current physical snapshot (`mj_getState` / `mj_setState`) to
    pure-physics headless simulation replicas (`has_offscreen_renderer=False`, 0 VRAM),
    injects domain randomization (+/-15% friction & mass jitter + independent disturbance RNG)
    to model real-world physical uncertainty, and evaluates K=16 candidate parameterization
    tuples in parallel across persistent worker processes.

    Automatically prunes candidates that miss the grasp, clip the support prop, slip under
    low friction, or tip over upon coaster touchdown, returning the highest-scoring
    collision-free action plan.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import multiprocessing as mp
from multiprocessing.connection import Connection
import time
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from envs.win_platform import setup_windows_runtime

setup_windows_runtime()

from controllers.skill_primitives import (
    R_CANONICAL_DOWN,
    GraspPlanParams,
    build_aligned_grasp_orientation,
    compute_in_hand_upright_target_rot,
    compute_osc_pose_action,
    estimate_pillar_axis_from_angles,
    get_eef_pose,
)
from envs.state_sync import PhysicsSnapshot, clone_state_to_replica, export_snapshot
from envs.tilt_recover_env import TiltRecoverPlaceEnv


@dataclass
class CandidateRolloutScore:
    candidate_idx: int
    label: str
    is_valid: bool
    failure_reason: str
    total_score: float
    grasped_cleanly: bool
    slipped_midair: bool
    placed_on_coaster: bool
    upright_at_rest: bool
    final_xy_err_m: float
    final_tilt_deg: float
    final_ang_vel: float
    sim_steps_used: int
    align_ratio: float
    axial_offset: float
    lateral_offset_xy: Tuple[float, float]
    yaw_offset_rad: float


def generate_k16_candidates(
    nominal: GraspPlanParams,
    num_candidates: int = 16,
) -> Tuple[List[GraspPlanParams], List[str]]:
    """
    Generate K=16 structured candidate grasp/reorientation parameterizations around
    `nominal` (Candidate 0 is always the exact System 2 nominal proposal).
    """
    s = float(np.clip(nominal.est_half_height / 0.052, 0.75, 1.25))
    tilt = float(nominal.est_tilt_deg)
    phi = float(nominal.est_azimuth_rad)

    # Unit vectors along lean direction u_hat and transverse jaw axis a_hat
    u_hat = np.array([np.cos(phi), np.sin(phi)], dtype=np.float64)
    a_hat = np.array([-np.sin(phi), np.cos(phi)], dtype=np.float64)

    def _make(
        align_r: float,
        ax_off: float,
        du: float = 0.0,
        da: float = 0.0,
        dyaw: float = 0.0,
        squeeze: int = 12,
    ) -> GraspPlanParams:
        lat_xy = (
            float(nominal.lateral_offset_xy[0] + du * u_hat[0] + da * a_hat[0]),
            float(nominal.lateral_offset_xy[1] + du * u_hat[1] + da * a_hat[1]),
        )
        p = copy.deepcopy(nominal)
        p.align_ratio = float(np.clip(align_r, 0.0, 0.96))
        p.axial_offset = float(ax_off)
        p.lateral_offset_xy = lat_xy
        p.yaw_offset_rad = float(nominal.yaw_offset_rad + dyaw)
        p.squeeze_steps = int(squeeze)
        return p

    cands: List[GraspPlanParams] = [copy.deepcopy(nominal)]
    labels: List[str] = ["c00_nominal"]

    if tilt > 65.0:
        # Toppled horizontal pillar: vary longitudinal grasp point, lateral centering & jaw yaw
        specs = [
            ("c01_flat_center_firm", 0.0, 0.000, 0.000, 0.000, 0.00, 15),
            ("c02_flat_cap_shift", 0.0, +0.012 * s, 0.000, 0.000, 0.00, 14),
            ("c03_flat_base_shift", 0.0, -0.012 * s, 0.000, 0.000, 0.00, 14),
            ("c04_flat_deep_base", 0.0, -0.020 * s, 0.000, 0.000, 0.00, 15),
            ("c05_flat_lat_pos_a", 0.0, -0.006 * s, 0.000, +0.009 * s, 0.00, 14),
            ("c06_flat_lat_neg_a", 0.0, -0.006 * s, 0.000, -0.009 * s, 0.00, 14),
            ("c07_flat_rad_pos_u", 0.0, 0.000, +0.010 * s, 0.000, 0.00, 14),
            ("c08_flat_rad_neg_u", 0.0, 0.000, -0.010 * s, 0.000, 0.00, 14),
            ("c09_flat_yaw_plus", 0.0, -0.006 * s, 0.000, 0.000, +0.16, 14),
            ("c10_flat_yaw_minus", 0.0, -0.006 * s, 0.000, 0.000, -0.16, 14),
            ("c11_flat_high_cap", 0.0, +0.018 * s, 0.000, 0.000, 0.00, 15),
            ("c12_flat_diag_pp", 0.0, -0.005 * s, +0.008 * s, +0.008 * s, 0.00, 14),
            ("c13_flat_diag_nn", 0.0, -0.005 * s, -0.008 * s, -0.008 * s, 0.00, 14),
            ("c14_flat_diag_pn", 0.0, +0.006 * s, +0.008 * s, -0.008 * s, 0.00, 14),
            ("c15_flat_diag_np", 0.0, +0.006 * s, -0.008 * s, +0.008 * s, 0.00, 14),
        ]
    elif tilt >= 10.0:
        # Leaning tilted pillar (10..65 deg): explore prop-clearing high axial grasps,
        # shallow-vs-steep wrist alignment, radial/transverse centering, and extra squeeze for low friction
        specs = [
            ("c01_high_ax_steep", 0.85, +0.021 * s, 0.000, 0.000, 0.00, 14),
            ("c02_very_high_ax", 0.92, +0.026 * s, +0.006 * s, 0.000, 0.00, 14),
            ("c03_mid_ax_rad_fwd", 0.80, +0.018 * s, +0.010 * s, 0.000, 0.00, 14),
            ("c04_mid_ax_rad_back", 0.78, +0.018 * s, -0.009 * s, 0.000, 0.00, 13),
            ("c05_shallow_ar_high", 0.40, +0.020 * s, +0.008 * s, 0.000, 0.00, 14),
            ("c06_moderate_ar_high", 0.60, +0.020 * s, +0.005 * s, 0.000, 0.00, 14),
            ("c07_low_ax_com", 0.70, +0.004 * s, 0.000, 0.000, 0.00, 13),
            ("c08_transverse_left", 0.84, +0.020 * s, 0.000, +0.009 * s, 0.00, 14),
            ("c09_transverse_right", 0.84, +0.020 * s, 0.000, -0.009 * s, 0.00, 14),
            ("c10_yaw_plus_high", 0.84, +0.021 * s, +0.004 * s, 0.000, +0.18, 14),
            ("c11_yaw_minus_high", 0.84, +0.021 * s, +0.004 * s, 0.000, -0.18, 14),
            ("c12_high_squeeze_fric", 0.86, +0.019 * s, +0.003 * s, 0.000, 0.00, 17),
            ("c13_top_cap_clear", 0.94, +0.027 * s, +0.012 * s, 0.000, 0.00, 15),
            ("c14_wide_rad_back", 0.80, +0.018 * s, -0.016 * s, -0.008 * s, 0.00, 15),
            ("c15_wide_transverse", 0.82, +0.020 * s, +0.014 * s, +0.014 * s, +0.08, 15),
        ]
    else:
        # Upright pillar: explore XY centering & axial grip height
        specs = [
            ("c01_up_high", 0.0, +0.018 * s, 0.000, 0.000, 0.00, 12),
            ("c02_up_com", 0.0, +0.003 * s, 0.000, 0.000, 0.00, 13),
            ("c03_up_dx_pos", 0.0, +0.012 * s, +0.008 * s, 0.000, 0.00, 12),
            ("c04_up_dx_neg", 0.0, +0.012 * s, -0.008 * s, 0.000, 0.00, 12),
            ("c05_up_dy_pos", 0.0, +0.012 * s, 0.000, +0.008 * s, 0.00, 12),
            ("c06_up_dy_neg", 0.0, +0.012 * s, 0.000, -0.008 * s, 0.00, 12),
            ("c07_up_yaw_pos", 0.0, +0.012 * s, 0.000, 0.000, +0.22, 12),
            ("c08_up_yaw_neg", 0.0, +0.012 * s, 0.000, 0.000, -0.22, 12),
            ("c09_up_firm", 0.0, +0.010 * s, 0.000, 0.000, 0.00, 16),
            ("c10_up_diag1", 0.0, +0.012 * s, +0.007 * s, +0.007 * s, 0.00, 13),
            ("c11_up_diag2", 0.0, +0.012 * s, -0.007 * s, -0.007 * s, 0.00, 13),
            ("c12_up_diag3", 0.0, +0.012 * s, +0.007 * s, -0.007 * s, 0.00, 13),
            ("c13_up_diag4", 0.0, +0.012 * s, -0.007 * s, +0.007 * s, 0.00, 13),
            ("c14_up_wide_x", 0.0, +0.014 * s, +0.013 * s, 0.000, 0.00, 13),
            ("c15_up_wide_y", 0.0, +0.014 * s, 0.000, +0.013 * s, 0.00, 13),
        ]

    for lbl, ar, ax, du, da, dyaw, sq in specs[: max(0, num_candidates - 1)]:
        cands.append(_make(ar, ax, du, da, dyaw, sq))
        labels.append(lbl)

    return cands[:num_candidates], labels[:num_candidates]


def _step_physics_fast(env: TiltRecoverPlaceEnv, action: np.ndarray) -> None:
    """
    Pure 500 Hz MuJoCo + OSC_POSE impedance step WITHOUT constructing robosuite's
    16 Python Observable dictionaries or camera renders. 100% bit-identical physics!
    """
    cfg_impulse = float(env.episode_params.get("lateral_impulse", 0.0))
    if cfg_impulse > 0.0 and not env.impulse_triggered:
        pillar_z = float(env.sim.data.body_xpos[env.pillar_body_id][2])
        if pillar_z > float(env.table_offset[2]) + 0.105:
            env.impulse_triggered = True
            env._pending_impulse_steps = 4
            angle = float(env.rng.uniform(0.0, 2.0 * np.pi))
            env._pending_impulse_force = np.array(
                [cfg_impulse * np.cos(angle), cfg_impulse * np.sin(angle), 0.0],
                dtype=np.float64,
            )

    if env._pending_impulse_steps > 0:
        env.sim.data._data.xfrc_applied[env.pillar_body_id, :3] = env._pending_impulse_force
        env.sim.data._data.xfrc_applied[env.pillar_body_id, 3:5] = 0.035 * env._pending_impulse_force[:2]
        env._pending_impulse_steps -= 1
    else:
        env.sim.data._data.xfrc_applied[env.pillar_body_id, :] = 0.0

    # Exact robosuite RobotEnv substep impedance loop
    n_substeps = int(env.control_timestep / env.model_timestep)
    policy_step = True
    for _ in range(n_substeps):
        env.sim.step1()
        env._pre_action(action, policy_step)
        env.sim.step2()
        policy_step = False

    env.timestep += 1
    if env._pending_impulse_steps == 0:
        env.sim.data._data.xfrc_applied[env.pillar_body_id, :] = 0.0


def _drive_pose_fast(
    env: TiltRecoverPlaceEnv,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    gripper_cmd: float,
    max_steps: int,
    pos_tol: float = 0.006,
    ori_tol_rad: float = 0.06,
    kp_pos: float = 16.0,
    kp_ori: float = 3.6,
    min_z_floor: Optional[float] = None,
    fixed_steps: bool = False,
) -> int:
    safe_target = np.array(target_pos, dtype=np.float64).copy()
    if min_z_floor is not None:
        safe_target[2] = max(safe_target[2], float(min_z_floor))

    used = 0
    for _ in range(max_steps):
        cur_pos, cur_rot = get_eef_pose(env)
        action, pos_err, ori_err = compute_osc_pose_action(
            cur_pos=cur_pos,
            cur_rot=cur_rot,
            target_pos=safe_target,
            target_rot=target_rot,
            gripper_cmd=gripper_cmd,
            kp_pos=kp_pos,
            kp_ori=kp_ori,
        )
        _step_physics_fast(env, action)
        used += 1
        if not fixed_steps and pos_err <= pos_tol and ori_err <= ori_tol_rad:
            break
    return used


def _read_jaw_width_fast(env: TiltRecoverPlaceEnv) -> float:
    robot = env.robots[0]
    g_idx = robot._ref_gripper_joint_pos_indexes
    if isinstance(g_idx, dict):
        g_idx = next(iter(g_idx.values()))
    gq = env.sim.data._data.qpos[g_idx]
    return float(abs(gq[0] - gq[1]))


def evaluate_single_candidate_on_replica(
    replica_env: TiltRecoverPlaceEnv,
    snapshot: PhysicsSnapshot,
    candidate_idx: int,
    label: str,
    params: GraspPlanParams,
    nominal_params: GraspPlanParams,
    coaster_pos: np.ndarray,
    friction_jitter: float = 0.15,
    mass_jitter: float = 0.15,
    rollout_seed: int = 1000,
) -> CandidateRolloutScore:
    """
    Execute fast headless pure-physics rollout of one candidate grasp-upright-place plan
    on a domain-randomized virtual replica and compute its physical risk/quality score.
    """
    rng = np.random.default_rng(rollout_seed + candidate_idx * 97)
    clone_state_to_replica(
        snapshot,
        replica_env,
        inject_domain_rand=(friction_jitter > 0.0 or mass_jitter > 0.0),
        friction_jitter=friction_jitter,
        mass_jitter=mass_jitter,
        rng=rng,
    )
    # Give replica its own causal RNG so future external disturbance direction cannot leak
    replica_env.rng = np.random.default_rng(rollout_seed + 7919 + candidate_idx * 31)

    table_z = float(replica_env.table_offset[2])
    steps_used = 0

    p_axis_init = estimate_pillar_axis_from_angles(params.est_tilt_deg, params.est_azimuth_rad)
    r_grasp = build_aligned_grasp_orientation(
        tilt_deg=params.est_tilt_deg,
        azimuth_rad=params.est_azimuth_rad,
        align_ratio=params.align_ratio,
        yaw_offset_rad=params.yaw_offset_rad,
    )

    if params.est_tilt_deg > 65.0:
        p_ax_flat = np.array([np.cos(params.est_azimuth_rad), np.sin(params.est_azimuth_rad), 0.0], dtype=np.float64)
        grasp_center = np.array(
            [
                params.est_pillar_pos[0] + float(params.lateral_offset_xy[0]) + params.axial_offset * p_ax_flat[0],
                params.est_pillar_pos[1] + float(params.lateral_offset_xy[1]) + params.axial_offset * p_ax_flat[1],
                table_z + max(0.0165, params.est_half_width * 0.95),
            ],
            dtype=np.float64,
        )
    else:
        grasp_center = params.est_pillar_pos.copy() + params.axial_offset * p_axis_init
        grasp_center[0] += float(params.lateral_offset_xy[0])
        grasp_center[1] += float(params.lateral_offset_xy[1])
        grasp_center[2] = max(grasp_center[2], table_z + 0.0165)

    min_grasp_z = table_z + 0.0155
    approach_dir = -r_grasp[:, 2]
    pregrasp_pos = grasp_center + 0.12 * approach_dir
    pregrasp_pos[2] = max(pregrasp_pos[2], table_z + 0.215)

    cur_p0, cur_r0 = get_eef_pose(replica_env)
    if cur_p0[2] < table_z + 0.205:
        safe_up = np.array([cur_p0[0], cur_p0[1], table_z + 0.215], dtype=np.float64)
        steps_used += _drive_pose_fast(
            replica_env, safe_up, cur_r0, -1.0, max_steps=10, pos_tol=0.012, min_z_floor=table_z + 0.15
        )

    # 1. Exact step-matched Pre-grasp Hover & Aligned Descent (matching skill_grasp_pillar)
    steps_used += _drive_pose_fast(
        replica_env,
        pregrasp_pos,
        r_grasp,
        -1.0,
        max_steps=38,
        pos_tol=0.005,
        ori_tol_rad=0.04,
        kp_ori=4.2,
        min_z_floor=table_z + 0.19,
    )
    steps_used += _drive_pose_fast(
        replica_env,
        grasp_center,
        r_grasp,
        -1.0,
        max_steps=24,
        pos_tol=0.0045,
        ori_tol_rad=0.06,
        kp_pos=14.0,
        min_z_floor=min_grasp_z,
    )

    # 2. Compliant Squeeze & capture local SE(3) grasp transform (u_local, d_local)
    steps_used += _drive_pose_fast(
        replica_env,
        grasp_center,
        r_grasp,
        +1.0,
        max_steps=params.squeeze_steps,
        fixed_steps=True,
        kp_pos=10.0,
        min_z_floor=min_grasp_z,
    )
    clamp_pos, clamp_rot = get_eef_pose(replica_env)

    # 3. Vertical Safe Lift (triggers mid-air micro-impulse perturbation under randomized friction/mass!)
    lift_pos = np.array([grasp_center[0], grasp_center[1], table_z + params.lift_clearance], dtype=np.float64)
    steps_used += _drive_pose_fast(
        replica_env,
        lift_pos,
        r_grasp,
        +1.0,
        max_steps=24,
        pos_tol=0.008,
        min_z_floor=min_grasp_z,
    )

    mujoco.mj_forward(replica_env.sim.model._model, replica_env.sim.data._data)
    jaw_after_lift = _read_jaw_width_fast(replica_env)
    lifted_z = float(replica_env.get_pillar_pos()[2])
    grasped_cleanly = (jaw_after_lift >= 0.013) and (lifted_z > table_z + 0.11)

    if not grasped_cleanly:
        return CandidateRolloutScore(
            candidate_idx=candidate_idx,
            label=label,
            is_valid=False,
            failure_reason="grasp_miss_or_prop_collision",
            total_score=-60.0,
            grasped_cleanly=False,
            slipped_midair=True,
            placed_on_coaster=False,
            upright_at_rest=False,
            final_xy_err_m=0.20,
            final_tilt_deg=float(replica_env.get_pillar_tilt_deg()),
            final_ang_vel=0.0,
            sim_steps_used=steps_used,
            align_ratio=params.align_ratio,
            axial_offset=params.axial_offset,
            lateral_offset_xy=params.lateral_offset_xy,
            yaw_offset_rad=params.yaw_offset_rad,
        )

    # 4. Step-matched Transport to Coaster Hover & In-Hand SO(3) Upright Reorientation
    u_local = clamp_rot.T @ p_axis_init
    d_local = clamp_rot.T @ (params.est_pillar_pos - clamp_pos)
    _, cur_rot = get_eef_pose(replica_env)
    hover_coaster = np.array([coaster_pos[0], coaster_pos[1], table_z + 0.23], dtype=np.float64)
    steps_used += _drive_pose_fast(
        replica_env,
        hover_coaster,
        cur_rot,
        +1.0,
        max_steps=22,
        pos_tol=0.007,
        ori_tol_rad=0.05,
    )

    _, cur_rot = get_eef_pose(replica_env)
    pred_axis = cur_rot @ u_local
    if float(np.rad2deg(np.arccos(np.clip(pred_axis[2], -1.0, 1.0)))) > 2.0:
        r_up = compute_in_hand_upright_target_rot(cur_rot, pred_axis)
        steps_used += _drive_pose_fast(
            replica_env,
            hover_coaster,
            r_up,
            +1.0,
            max_steps=26,
            pos_tol=0.007,
            ori_tol_rad=0.045,
            kp_ori=3.6,
        )

    mujoco.mj_forward(replica_env.sim.model._model, replica_env.sim.data._data)
    slipped_midair = (_read_jaw_width_fast(replica_env) < 0.012) or (
        float(replica_env.get_pillar_pos()[2]) < table_z + 0.11
    )
    if slipped_midair:
        return CandidateRolloutScore(
            candidate_idx=candidate_idx,
            label=label,
            is_valid=False,
            failure_reason="midair_impulse_or_reorient_slip",
            total_score=-45.0,
            grasped_cleanly=True,
            slipped_midair=True,
            placed_on_coaster=False,
            upright_at_rest=False,
            final_xy_err_m=0.15,
            final_tilt_deg=float(replica_env.get_pillar_tilt_deg()),
            final_ang_vel=0.0,
            sim_steps_used=steps_used,
            align_ratio=params.align_ratio,
            axial_offset=params.axial_offset,
            lateral_offset_xy=params.lateral_offset_xy,
            yaw_offset_rad=params.yaw_offset_rad,
        )

    # 5. Step-matched Coaster Touchdown, Compliant Release & Gravity Stability Check
    _, up_eef_rot = get_eef_pose(replica_env)
    delta_p_world = up_eef_rot @ d_local
    tx = float(coaster_pos[0] - delta_p_world[0] + params.place_xy_offset[0])
    ty = float(coaster_pos[1] - delta_p_world[1] + params.place_xy_offset[1])
    coaster_z = float(coaster_pos[2])
    place_eef_z = max(float(coaster_z + params.est_half_height - delta_p_world[2] + 0.0025), coaster_z + 0.025)
    place_pos = np.array([tx, ty, place_eef_z], dtype=np.float64)

    steps_used += _drive_pose_fast(
        replica_env,
        np.array([tx, ty, coaster_z + 0.22], dtype=np.float64),
        up_eef_rot,
        +1.0,
        max_steps=28,
        pos_tol=0.006,
        ori_tol_rad=0.045,
    )
    steps_used += _drive_pose_fast(
        replica_env,
        place_pos,
        up_eef_rot,
        +1.0,
        max_steps=26,
        pos_tol=0.004,
        ori_tol_rad=0.04,
        kp_pos=12.0,
    )
    steps_used += _drive_pose_fast(
        replica_env,
        place_pos,
        up_eef_rot,
        -1.0,
        max_steps=8,
        fixed_steps=True,
        kp_pos=10.0,
    )
    retract_pos = np.array([tx - 0.045, ty, coaster_z + 0.20], dtype=np.float64)
    steps_used += _drive_pose_fast(
        replica_env,
        retract_pos,
        R_CANONICAL_DOWN,
        -1.0,
        max_steps=12,
        pos_tol=0.015,
    )

    mujoco.mj_forward(replica_env.sim.model._model, replica_env.sim.data._data)
    metrics = replica_env.get_task_metrics()
    pillar_qvel = replica_env.sim.data.get_joint_qvel(replica_env.pillar_joint_name)
    ang_vel = float(np.linalg.norm(pillar_qvel[3:6]))

    xy_err = float(metrics["xy_dist_to_target"])
    tilt_deg = float(metrics["tilt_deg"])
    h_err = abs(float(metrics["bottom_height_err"]))
    placed_ok = bool(metrics["is_on_coaster"] and metrics["is_released"])
    upright_ok = bool(tilt_deg < 9.5 and ang_vel < 0.65)
    is_valid = bool(placed_ok and upright_ok)

    if not placed_ok:
        reason = "off_coaster_or_unreleased"
    elif not upright_ok:
        reason = "toppled_on_coaster_touchdown"
    else:
        reason = "valid"

    reg_dev = (
        abs(params.align_ratio - nominal_params.align_ratio)
        + 12.0 * abs(params.axial_offset - nominal_params.axial_offset)
        + 12.0 * float(np.hypot(params.lateral_offset_xy[0], params.lateral_offset_xy[1]))
    )
    score = (
        (60.0 if is_valid else 0.0)
        + (15.0 if placed_ok else 0.0)
        - 320.0 * xy_err
        - 0.80 * tilt_deg
        - 6.0 * ang_vel
        - 35.0 * h_err
        - 1.0 * reg_dev
    )

    return CandidateRolloutScore(
        candidate_idx=candidate_idx,
        label=label,
        is_valid=is_valid,
        failure_reason=reason,
        total_score=round(float(score), 4),
        grasped_cleanly=True,
        slipped_midair=False,
        placed_on_coaster=placed_ok,
        upright_at_rest=upright_ok,
        final_xy_err_m=round(xy_err, 5),
        final_tilt_deg=round(tilt_deg, 2),
        final_ang_vel=round(ang_vel, 4),
        sim_steps_used=steps_used,
        align_ratio=params.align_ratio,
        axial_offset=params.axial_offset,
        lateral_offset_xy=params.lateral_offset_xy,
        yaw_offset_rad=params.yaw_offset_rad,
    )


def _persistent_worker_loop(conn: Connection, worker_id: int) -> None:
    """Persistent Windows child process holding one warm headless pure-physics TiltRecoverPlaceEnv."""
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    setup_windows_runtime()
    replica_env = TiltRecoverPlaceEnv(
        suite_name="ID-Clean",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=False,
        horizon=500,
        seed=9000 + worker_id,
    )
    replica_env.reset()
    conn.send(("READY", worker_id))

    try:
        while True:
            msg = conn.recv()
            if msg is None or msg[0] == "CLOSE":
                break
            cmd, payload = msg
            if cmd == "EVAL_BATCH":
                snapshot: PhysicsSnapshot = payload["snapshot"]
                batch_items = payload["items"]
                nominal_params: GraspPlanParams = payload["nominal_params"]
                coaster_pos: np.ndarray = payload["coaster_pos"]
                f_jit: float = payload["friction_jitter"]
                m_jit: float = payload["mass_jitter"]
                r_seed: int = payload["rollout_seed"]

                batch_scores: List[CandidateRolloutScore] = []
                for c_idx, lbl, p in batch_items:
                    sc = evaluate_single_candidate_on_replica(
                        replica_env=replica_env,
                        snapshot=snapshot,
                        candidate_idx=c_idx,
                        label=lbl,
                        params=p,
                        nominal_params=nominal_params,
                        coaster_pos=coaster_pos,
                        friction_jitter=f_jit,
                        mass_jitter=m_jit,
                        rollout_seed=r_seed,
                    )
                    batch_scores.append(sc)
                conn.send(("OK", batch_scores))
    finally:
        replica_env.close()
        conn.close()


class RolloutVerifier:
    """
    Sim-in-the-Loop K=16 Candidate Action Verifier supporting both persistent
    multi-process parallel execution and single-replica serial execution (for speedup benchmarking).
    """

    def __init__(
        self,
        num_candidates: int = 16,
        num_workers: int = 8,
        mode: str = "parallel",  # "parallel" | "serial"
        friction_jitter: float = 0.15,
        mass_jitter: float = 0.15,
        seed: int = 42,
    ):
        if mode not in ("parallel", "serial"):
            raise ValueError(f"mode must be 'parallel' or 'serial', got '{mode}'")
        self.num_candidates = num_candidates
        self.num_workers = max(1, min(num_workers, num_candidates))
        self.mode = mode
        self.friction_jitter = friction_jitter
        self.mass_jitter = mass_jitter
        self._call_counter = 0
        self._seed = seed

        self._serial_replica: Optional[TiltRecoverPlaceEnv] = None
        self._workers: List[mp.Process] = []
        self._conns: List[Connection] = []

        if self.mode == "parallel" and self.num_workers > 1:
            self._init_worker_pool()
        else:
            self._init_serial_replica()

    def _init_serial_replica(self) -> None:
        if self._serial_replica is None:
            self._serial_replica = TiltRecoverPlaceEnv(
                suite_name="ID-Clean",
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                use_object_obs=False,
                horizon=500,
                seed=8888,
            )
            self._serial_replica.reset()

    def _init_worker_pool(self) -> None:
        ctx = mp.get_context("spawn")
        for wid in range(self.num_workers):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(target=_persistent_worker_loop, args=(child_conn, wid), daemon=True)
            proc.start()
            child_conn.close()
            self._workers.append(proc)
            self._conns.append(parent_conn)

        # Wait for all persistent workers to finish warm-initializing their headless MuJoCo models
        for conn in self._conns:
            tag, _ = conn.recv()
            assert tag == "READY"

    def set_mode(self, mode: str) -> None:
        if mode not in ("parallel", "serial"):
            raise ValueError(f"Invalid mode '{mode}'")
        self.mode = mode
        if mode == "serial":
            self._init_serial_replica()
        elif not self._workers and self.num_workers > 1:
            self._init_worker_pool()

    def verify_and_select(
        self,
        env: TiltRecoverPlaceEnv,
        nominal_params: GraspPlanParams,
        perceived_state: Any,
    ) -> Dict[str, Any]:
        """
        Export live physical snapshot from `env`, evaluate K=16 candidate parameterizations
        in domain-randomized headless replicas, reject invalid/risky candidates, and return
        the highest-scoring action parameters + diagnostic telemetry.
        """
        t0 = time.perf_counter()
        self._call_counter += 1
        rollout_seed = self._seed * 10000 + self._call_counter * 131

        snapshot = export_snapshot(env)
        coaster_pos = np.asarray(perceived_state.est_coaster_pos, dtype=np.float64).copy()
        candidates, labels = generate_k16_candidates(nominal_params, num_candidates=self.num_candidates)

        if self.mode == "parallel" and len(self._conns) > 1:
            scores = self._evaluate_parallel(snapshot, candidates, labels, nominal_params, coaster_pos, rollout_seed)
        else:
            scores = self._evaluate_serial(snapshot, candidates, labels, nominal_params, coaster_pos, rollout_seed)

        scores_sorted = sorted(scores, key=lambda s: s.total_score, reverse=True)
        best_score = scores_sorted[0]
        best_params = candidates[best_score.candidate_idx]

        num_valid = sum(int(s.is_valid) for s in scores)
        num_rejected = len(scores) - num_valid
        nominal_score = scores[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "best_params": best_params,
            "best_score": best_score,
            "nominal_score": nominal_score,
            "nominal_was_invalid": not nominal_score.is_valid,
            "rescued_nominal_failure": bool((not nominal_score.is_valid) and best_score.is_valid),
            "num_candidates": len(scores),
            "num_valid": num_valid,
            "num_rejected": num_rejected,
            "rejection_rate_pct": round(100.0 * num_rejected / max(1, len(scores)), 2),
            "latency_ms": round(elapsed_ms, 2),
            "mode": self.mode,
            "all_scores": [asdict(s) for s in scores],
        }

    def _evaluate_serial(
        self,
        snapshot: PhysicsSnapshot,
        candidates: List[GraspPlanParams],
        labels: List[str],
        nominal_params: GraspPlanParams,
        coaster_pos: np.ndarray,
        rollout_seed: int,
    ) -> List[CandidateRolloutScore]:
        self._init_serial_replica()
        assert self._serial_replica is not None
        out: List[CandidateRolloutScore] = []
        for idx, (cand, lbl) in enumerate(zip(candidates, labels)):
            sc = evaluate_single_candidate_on_replica(
                replica_env=self._serial_replica,
                snapshot=snapshot,
                candidate_idx=idx,
                label=lbl,
                params=cand,
                nominal_params=nominal_params,
                coaster_pos=coaster_pos,
                friction_jitter=self.friction_jitter,
                mass_jitter=self.mass_jitter,
                rollout_seed=rollout_seed,
            )
            out.append(sc)
        return out

    def _evaluate_parallel(
        self,
        snapshot: PhysicsSnapshot,
        candidates: List[GraspPlanParams],
        labels: List[str],
        nominal_params: GraspPlanParams,
        coaster_pos: np.ndarray,
        rollout_seed: int,
    ) -> List[CandidateRolloutScore]:
        n_w = len(self._conns)
        buckets: List[List[Tuple[int, str, GraspPlanParams]]] = [[] for _ in range(n_w)]
        for idx, (cand, lbl) in enumerate(zip(candidates, labels)):
            buckets[idx % n_w].append((idx, lbl, cand))

        active_conns: List[Connection] = []
        for wid, items in enumerate(buckets):
            if not items:
                continue
            self._conns[wid].send(
                (
                    "EVAL_BATCH",
                    {
                        "snapshot": snapshot,
                        "items": items,
                        "nominal_params": nominal_params,
                        "coaster_pos": coaster_pos,
                        "friction_jitter": self.friction_jitter,
                        "mass_jitter": self.mass_jitter,
                        "rollout_seed": rollout_seed,
                    },
                )
            )
            active_conns.append(self._conns[wid])

        all_scores: List[CandidateRolloutScore] = []
        for conn in active_conns:
            tag, batch_res = conn.recv()
            if tag != "OK":
                raise RuntimeError(f"Sim-in-the-Loop worker error: {tag}")
            all_scores.extend(batch_res)

        all_scores.sort(key=lambda x: x.candidate_idx)
        return all_scores

    def close(self) -> None:
        if self._serial_replica is not None:
            self._serial_replica.close()
            self._serial_replica = None
        for conn in self._conns:
            try:
                conn.send(("CLOSE", None))
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        for proc in self._workers:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
        self._conns.clear()
        self._workers.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
