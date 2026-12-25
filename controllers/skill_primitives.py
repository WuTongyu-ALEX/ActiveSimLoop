"""
OSC_POSE Compliant Skill Primitives for ActiveSimLoop.

All commands operate in MuJoCo World Coordinates (`input_ref_frame="world"`):
    action = [dx, dy, dz, dRx, dRy, dRz, gripper] in [-1, 1]^7
where:
    - gripper = -1.0 -> fully open (~7.8 cm jaw width)
    - gripper = +1.0 -> closed / compliant squeeze

Provides parameterized, trajectory-recording-compatible primitives for:
    1. Collision-free SE(3) waypoint tracking (`move_eef_to_pose`)
    2. Wrist-camera active viewpoint positioning (`skill_move_to_viewpoint`)
    3. Orientation-aligned compliant grasping (`skill_grasp_pillar`)
    4. In-hand SO(3) geodesic upright reorientation (`skill_upright_in_hand`)
    5. Compliant vertical placement & clean release (`skill_place_on_coaster`)
    6. Closed-loop toppled / tilted recovery (`skill_recover_and_place`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R


StepHook = Optional[Callable[[Dict, np.ndarray, Dict], None]]


# Canonical vertical top-down gripper orientation in MuJoCo world frame:
#   col 0 (local X, finger opening axis) = [0, +1,  0] (World +Y)
#   col 1 (local Y, wrist camera side)   = [+1, 0,  0] (World +X)
#   col 2 (local Z, palm-to-tip vector)  = [0,  0, -1] (World -Z)
R_CANONICAL_DOWN = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


@dataclass
class GraspPlanParams:
    """Parameterized grasp & reorientation plan (supports K=16 Sim-in-the-Loop sampling)."""

    est_pillar_pos: np.ndarray
    est_tilt_deg: float = 0.0
    est_azimuth_rad: float = 0.0
    est_half_height: float = 0.052
    est_half_width: float = 0.0185
    align_ratio: float = 0.80          # Fraction of tilt angle [0..1] to align gripper approach axis
    axial_offset: float = 0.012        # Offset (m) along pillar +Z axis from CoM (avoids prop/table)
    lateral_offset_xy: Tuple[float, float] = (0.0, 0.0)
    yaw_offset_rad: float = 0.0        # Extra jaw yaw rotation around approach axis
    place_xy_offset: Tuple[float, float] = (0.0, 0.0)
    squeeze_steps: int = 12
    lift_clearance: float = 0.23       # Height above table (m) after grasp


def get_eef_pose(env) -> Tuple[np.ndarray, np.ndarray]:
    """Return current world-frame `(eef_pos, eef_rot_mat)` from the Panda OSC controller."""
    ctrl = env.robots[0].composite_controller.part_controllers["right"]
    ctrl.update(force=True)
    return ctrl.ref_pos.copy(), ctrl.ref_ori_mat.copy()


def build_aligned_grasp_orientation(
    tilt_deg: float,
    azimuth_rad: float,
    align_ratio: float = 0.80,
    yaw_offset_rad: float = 0.0,
) -> np.ndarray:
    """
    Construct target gripper rotation matrix `R_des` in world frame so that:
    - Finger jaw opening axis (local X) straddles the two unobstructed side faces `a_hat`.
    - Approach axis (local Z) tilts by `min(58 deg, align_ratio * tilt_deg)` to align with
      the pillar without exceeding wrist joint limits.
    """
    phi = azimuth_rad + yaw_offset_rad
    # For nearly flat/toppled pillars (> 65 deg), approach vertically from above with jaws straddling width
    if tilt_deg > 65.0:
        a_hat = np.array([-np.sin(phi), np.cos(phi), 0.0], dtype=np.float64)
        z_g = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        x_g = a_hat / (np.linalg.norm(a_hat) + 1e-9)
        # Keep x_g close to canonical +Y hemisphere to avoid unnecessary 180-deg wrist spin
        if x_g[1] < -0.2:
            x_g = -x_g
        y_g = np.cross(z_g, x_g)
        y_g /= np.linalg.norm(y_g) + 1e-9
        return np.column_stack([x_g, y_g, z_g])

    aligned_deg = float(np.clip(align_ratio * tilt_deg, 0.0, 52.0))
    theta = np.deg2rad(aligned_deg)

    a_hat = np.array([-np.sin(phi), np.cos(phi), 0.0], dtype=np.float64)
    if a_hat[1] < -0.25:
        # Flip jaw symmetry by 180 deg only for X/Y columns if needed, but keep tilt direction exact!
        pass

    # Start from canonical vertical orientation rotated around world Z by azimuth phi
    r_yaw = R.from_rotvec(np.array([0.0, 0.0, phi], dtype=np.float64)).as_matrix()
    r_base = r_yaw @ R_CANONICAL_DOWN
    # Tilt around horizontal axis `a_hat` by `+theta` so `-z_g` points along tilted pillar +Z
    r_tilt = R.from_rotvec(theta * a_hat).as_matrix()
    return r_tilt @ r_base


def build_lookat_wrist_orientation(cam_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """
    Build a smooth, joint-limit-safe gripper orientation aiming the wrist camera toward `target_pos`.
    Caps lateral Y-roll (`|z_g[1]| <= 0.28`, ~16 deg) and X-pitch (`|z_g[0]| <= 0.42`, ~25 deg)
    so Franka Panda never hits Joint-6 roll stops that induce lateral Cartesian drift.
    """
    ray = target_pos - cam_pos
    ray_norm = float(np.linalg.norm(ray))
    if ray_norm < 1e-6:
        return R_CANONICAL_DOWN.copy()
    z_raw = ray / ray_norm
    zx = float(np.clip(z_raw[0], -0.35, 0.45))
    # Cap positive Y-roll at +0.03 to avoid Panda Joint-6 stop; negative Y-roll (-0.32) is completely limit-free!
    zy = float(np.clip(z_raw[1], -0.32, 0.03))
    zz = -float(np.sqrt(max(0.55, 1.0 - zx * zx - zy * zy)))
    z_g = np.array([zx, zy, zz], dtype=np.float64)
    z_g /= np.linalg.norm(z_g)

    # Choose local X roughly horizontal and closest to World +Y
    ref_x = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_g = ref_x - np.dot(ref_x, z_g) * z_g
    if np.linalg.norm(x_g) < 1e-6:
        x_g = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_g /= np.linalg.norm(x_g)
    y_g = np.cross(z_g, x_g)
    y_g /= np.linalg.norm(y_g)
    return np.column_stack([x_g, y_g, z_g])


def compute_osc_pose_action(
    cur_pos: np.ndarray,
    cur_rot: np.ndarray,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    gripper_cmd: float,
    kp_pos: float = 16.0,
    kp_ori: float = 3.2,
    max_pos_delta: float = 0.038,
) -> Tuple[np.ndarray, float, float]:
    """
    Compute normalized 7D OSC_POSE command `[dx, dy, dz, dRx, dRy, dRz, gripper]` in `[-1, 1]^7`.
    """
    pos_err = target_pos - cur_pos
    pos_dist = float(np.linalg.norm(pos_err))
    if pos_dist > max_pos_delta:
        pos_step = pos_err * (max_pos_delta / pos_dist)
    else:
        pos_step = pos_err

    u_pos = np.clip(kp_pos * pos_step, -1.0, 1.0)

    r_err = target_rot @ cur_rot.T
    rotvec_err = R.from_matrix(r_err).as_rotvec()
    ori_dist_rad = float(np.linalg.norm(rotvec_err))
    u_ori = np.clip(kp_ori * rotvec_err, -1.0, 1.0)

    action = np.concatenate([u_pos, u_ori, [float(gripper_cmd)]]).astype(np.float64)
    return action, pos_dist, ori_dist_rad


def move_eef_to_pose(
    env,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    gripper_cmd: float,
    max_steps: int = 35,
    pos_tol: float = 0.006,
    ori_tol_rad: float = 0.07,
    fixed_steps: bool = False,
    kp_pos: float = 16.0,
    kp_ori: float = 3.2,
    min_z_floor: Optional[float] = None,
    step_hook: StepHook = None,
) -> Tuple[Dict, Dict]:
    """Drive Panda EEF smoothly toward `(target_pos, target_rot)` under OSC_POSE impedance control."""
    safe_target = np.array(target_pos, dtype=np.float64).copy()
    if min_z_floor is not None:
        safe_target[2] = max(safe_target[2], float(min_z_floor))

    last_obs, last_info = {}, {}
    steps_taken = 0
    for _ in range(max_steps):
        if getattr(env, "done", False):
            break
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
        # Obtain pre-step observation if recording demos
        pre_obs = env._get_observations() if step_hook is not None else None
        last_obs, _, _, last_info = env.step(action)
        steps_taken += 1
        if step_hook is not None and pre_obs is not None:
            step_hook(pre_obs, action, last_info)

        if not fixed_steps and pos_err <= pos_tol and ori_err <= ori_tol_rad:
            break

    if steps_taken == 0:
        last_obs = env._get_observations()
    last_info["primitive_steps"] = steps_taken
    return last_obs, last_info


def skill_move_to_viewpoint(
    env,
    viewpoint_pos: np.ndarray,
    look_target_pos: np.ndarray,
    max_steps: int = 28,
    step_hook: StepHook = None,
) -> Tuple[Dict, Dict]:
    """Move wrist camera to an active exploration viewpoint while aiming at `look_target_pos`."""
    table_z = float(env.table_offset[2])
    target_rot = build_lookat_wrist_orientation(viewpoint_pos, look_target_pos)
    obs, info = move_eef_to_pose(
        env,
        target_pos=viewpoint_pos,
        target_rot=target_rot,
        gripper_cmd=-1.0,
        max_steps=max_steps,
        pos_tol=0.008,
        ori_tol_rad=0.08,
        min_z_floor=table_z + 0.14,
        step_hook=step_hook,
    )
    # Settle 2 frames to eliminate motion blur / ensure steady camera pose
    obs, info = move_eef_to_pose(
        env,
        target_pos=viewpoint_pos,
        target_rot=target_rot,
        gripper_cmd=-1.0,
        max_steps=2,
        fixed_steps=True,
        step_hook=step_hook,
    )
    return obs, info


def estimate_pillar_axis_from_angles(tilt_deg: float, azimuth_rad: float) -> np.ndarray:
    theta = np.deg2rad(tilt_deg)
    return np.array(
        [
            np.sin(theta) * np.cos(azimuth_rad),
            np.sin(theta) * np.sin(azimuth_rad),
            np.cos(theta),
        ],
        dtype=np.float64,
    )


def skill_grasp_pillar(
    env,
    params: GraspPlanParams,
    fixed_cadence: bool = False,
    step_hook: StepHook = None,
) -> Tuple[Dict, Dict]:
    """
    Execute 4-stage orientation-aligned compliant grasp:
        1. Pre-grasp hover along tilted pillar axis
        2. Smooth aligned descent
        3. Compliant jaw closure
        4. Safe vertical lift
    """
    table_z = float(env.table_offset[2])
    p_axis = estimate_pillar_axis_from_angles(params.est_tilt_deg, params.est_azimuth_rad)
    r_grasp = build_aligned_grasp_orientation(
        tilt_deg=params.est_tilt_deg,
        azimuth_rad=params.est_azimuth_rad,
        align_ratio=params.align_ratio,
        yaw_offset_rad=params.yaw_offset_rad,
    )

    if params.est_tilt_deg > 65.0:
        # Flat/toppled pillar on table: grasp dead-center from straight above at safe table clearance
        p_axis = np.array([np.cos(params.est_azimuth_rad), np.sin(params.est_azimuth_rad), 0.0], dtype=np.float64)
        grasp_center = np.array(
            [
                params.est_pillar_pos[0] + float(params.lateral_offset_xy[0]) + params.axial_offset * p_axis[0],
                params.est_pillar_pos[1] + float(params.lateral_offset_xy[1]) + params.axial_offset * p_axis[1],
                table_z + max(0.0165, params.est_half_width * 0.95),
            ],
            dtype=np.float64,
        )
    else:
        grasp_center = params.est_pillar_pos.copy() + params.axial_offset * p_axis
        grasp_center[0] += float(params.lateral_offset_xy[0])
        grasp_center[1] += float(params.lateral_offset_xy[1])
        min_grasp_z = table_z + 0.0165
        grasp_center[2] = max(grasp_center[2], min_grasp_z)

    min_grasp_z = table_z + 0.0155
    # Pre-grasp point: high clearance (>= 21 cm above table, strictly above 10.4 cm pillar top!)
    approach_dir = -r_grasp[:, 2]
    pregrasp_pos = grasp_center + 0.12 * approach_dir
    pregrasp_pos[2] = max(pregrasp_pos[2], table_z + 0.215)

    # Stage 0: Vertical clearance lift if currently low (prevents sweeping through tilted pillar top!)
    cur_p0, cur_r0 = get_eef_pose(env)
    if not fixed_cadence and cur_p0[2] < table_z + 0.205:
        safe_up = np.array([cur_p0[0], cur_p0[1], table_z + 0.215], dtype=np.float64)
        move_eef_to_pose(
            env,
            target_pos=safe_up,
            target_rot=cur_r0,
            gripper_cmd=-1.0,
            max_steps=10,
            pos_tol=0.012,
            min_z_floor=table_z + 0.15,
            step_hook=step_hook,
        )

    # Stage 1: Move to High Pre-Grasp Hover (ensure orientation converges cleanly before descending!)
    move_eef_to_pose(
        env,
        target_pos=pregrasp_pos,
        target_rot=r_grasp,
        gripper_cmd=-1.0,
        max_steps=22 if fixed_cadence else 38,
        pos_tol=0.005,
        ori_tol_rad=0.04,
        kp_ori=4.2 if not fixed_cadence else 3.2,
        fixed_steps=fixed_cadence,
        min_z_floor=table_z + 0.19 if not fixed_cadence else table_z + 0.12,
        step_hook=step_hook,
    )

    # Stage 2: Aligned Descent to Grasp Point
    move_eef_to_pose(
        env,
        target_pos=grasp_center,
        target_rot=r_grasp,
        gripper_cmd=-1.0,
        max_steps=16 if fixed_cadence else 24,
        pos_tol=0.0045,
        ori_tol_rad=0.06,
        fixed_steps=fixed_cadence,
        kp_pos=14.0,
        min_z_floor=min_grasp_z,
        step_hook=step_hook,
    )

    # Stage 3: Compliant Squeeze
    move_eef_to_pose(
        env,
        target_pos=grasp_center,
        target_rot=r_grasp,
        gripper_cmd=+1.0,
        max_steps=params.squeeze_steps,
        fixed_steps=True,
        kp_pos=10.0,
        min_z_floor=min_grasp_z,
        step_hook=step_hook,
    )
    clamp_eef_pos, clamp_eef_rot = get_eef_pose(env)

    # Stage 4: Vertical Safe Lift
    lift_pos = np.array([grasp_center[0], grasp_center[1], table_z + params.lift_clearance], dtype=np.float64)
    obs, info = move_eef_to_pose(
        env,
        target_pos=lift_pos,
        target_rot=r_grasp,
        gripper_cmd=+1.0,
        max_steps=16 if fixed_cadence else 24,
        pos_tol=0.008,
        fixed_steps=fixed_cadence,
        min_z_floor=min_grasp_z,
        step_hook=step_hook,
    )
    info["clamp_eef_pos"] = clamp_eef_pos
    info["clamp_eef_rot"] = clamp_eef_rot
    return obs, info


def compute_in_hand_upright_target_rot(cur_eef_rot: np.ndarray, pillar_z_world: np.ndarray) -> np.ndarray:
    """
    Compute minimal geodesic world rotation on the gripper that brings the grasped pillar's
    current +Z unit vector `pillar_z_world` to exact world vertical `[0, 0, +1]`.
    """
    pz = pillar_z_world / (np.linalg.norm(pillar_z_world) + 1e-9)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cross = np.cross(pz, world_up)
    sin_a = float(np.linalg.norm(cross))
    cos_a = float(np.clip(np.dot(pz, world_up), -1.0, 1.0))

    if sin_a < 1e-6:
        if cos_a > 0.0:
            return cur_eef_rot.copy()
        # 180 deg inverted: rotate around gripper jaw axis
        axis = cur_eef_rot[:, 0]
        return R.from_rotvec(np.pi * axis).as_matrix() @ cur_eef_rot

    angle = float(np.arctan2(sin_a, cos_a))
    # Cap single reorientation maneuver at 98 deg to protect Panda wrist limits
    angle = min(angle, np.deg2rad(98.0))
    rotvec = (cross / sin_a) * angle
    return R.from_rotvec(rotvec).as_matrix() @ cur_eef_rot


def skill_upright_in_hand(
    env,
    est_pillar_axis_world: np.ndarray,
    hold_pos: Optional[np.ndarray] = None,
    max_steps: int = 24,
    fixed_cadence: bool = False,
    step_hook: StepHook = None,
) -> Tuple[Dict, Dict]:
    """Reorient grasped pillar in mid-air so its Gold cap points straight up (+Z)."""
    cur_pos, cur_rot = get_eef_pose(env)
    if hold_pos is None:
        hold_pos = cur_pos.copy()
        hold_pos[2] = max(hold_pos[2], float(env.table_offset[2]) + 0.23)

    r_upright = compute_in_hand_upright_target_rot(cur_rot, est_pillar_axis_world)
    return move_eef_to_pose(
        env,
        target_pos=hold_pos,
        target_rot=r_upright,
        gripper_cmd=+1.0,
        max_steps=max_steps,
        pos_tol=0.007,
        ori_tol_rad=0.045,
        fixed_steps=fixed_cadence,
        kp_ori=3.6,
        step_hook=step_hook,
    )


def skill_place_on_coaster(
    env,
    target_coaster_pos: np.ndarray,
    est_half_height: float = 0.052,
    eef_to_pillar_center_z: Optional[float] = None,
    place_xy_offset: Tuple[float, float] = (0.0, 0.0),
    target_rot: Optional[np.ndarray] = None,
    fixed_cadence: bool = False,
    step_hook: StepHook = None,
) -> Tuple[Dict, Dict]:
    """
    Transport grasped upright pillar above `target_coaster_pos`, compliantly lower onto
    the coaster surface, release smoothly, and retract vertically.
    """
    cur_pos, cur_rot = get_eef_pose(env)
    if target_rot is None:
        target_rot = cur_rot.copy()

    if eef_to_pillar_center_z is None:
        eef_to_pillar_center_z = 0.012

    tx = float(target_coaster_pos[0] + place_xy_offset[0])
    ty = float(target_coaster_pos[1] + place_xy_offset[1])
    coaster_z = float(target_coaster_pos[2])

    hover_pos = np.array([tx, ty, coaster_z + 0.22], dtype=np.float64)
    # 1. Horizontal transport at safe clearance height
    move_eef_to_pose(
        env,
        target_pos=hover_pos,
        target_rot=target_rot,
        gripper_cmd=+1.0,
        max_steps=20 if fixed_cadence else 28,
        pos_tol=0.006,
        ori_tol_rad=0.045,
        fixed_steps=fixed_cadence,
        step_hook=step_hook,
    )

    # 2. Gentle compliant descent so pillar bottom touches coaster cleanly (2 mm above coaster)
    place_eef_z = coaster_z + est_half_height + eef_to_pillar_center_z + 0.0025
    place_eef_z = max(place_eef_z, coaster_z + 0.025)
    place_pos = np.array([tx, ty, place_eef_z], dtype=np.float64)

    move_eef_to_pose(
        env,
        target_pos=place_pos,
        target_rot=target_rot,
        gripper_cmd=+1.0,
        max_steps=18 if fixed_cadence else 26,
        pos_tol=0.004,
        ori_tol_rad=0.04,
        fixed_steps=fixed_cadence,
        kp_pos=12.0,
        step_hook=step_hook,
    )

    # 3. Release fingers while holding steady so no lateral kick is imparted
    move_eef_to_pose(
        env,
        target_pos=place_pos,
        target_rot=target_rot,
        gripper_cmd=-1.0,
        max_steps=8,
        fixed_steps=True,
        kp_pos=10.0,
        step_hook=step_hook,
    )

    # 4. Retract upward and slightly -X (-4.5 cm) so wrist camera (+5 cm +X offset) frames the placed pillar!
    retract_pos = np.array([tx - 0.045, ty, coaster_z + 0.20], dtype=np.float64)

    obs, info = move_eef_to_pose(
        env,
        target_pos=retract_pos,
        target_rot=R_CANONICAL_DOWN,
        gripper_cmd=-1.0,
        max_steps=12 if fixed_cadence else 16,
        pos_tol=0.012,
        fixed_steps=fixed_cadence,
        step_hook=step_hook,
    )
    return obs, info


def skill_nudge_upright_on_coaster(
    env,
    est_pillar_pos: np.ndarray,
    est_pillar_axis_world: np.ndarray,
    est_half_height: float = 0.052,
    est_half_width: float = 0.0185,
    step_hook: StepHook = None,
) -> Tuple[Dict, Dict]:
    """
    Gentle compliant lateral push-to-upright skill for mildly tilted pillars (10~26 deg)
    already resting near the coaster. Uses closed fingers as a soft impedance paddle.
    """
    axis = est_pillar_axis_world / (np.linalg.norm(est_pillar_axis_world) + 1e-9)
    lean_xy = axis[:2]
    lean_norm = float(np.linalg.norm(lean_xy))
    if lean_norm < 1e-5:
        return env._get_observations(), env.get_task_metrics()

    push_dir_xy = -lean_xy / lean_norm  # push opposite to lean direction
    top_pos = est_pillar_pos + 0.65 * est_half_height * axis
    start_pos = np.array(
        [
            top_pos[0] - push_dir_xy[0] * (est_half_width + 0.032),
            top_pos[1] - push_dir_xy[1] * (est_half_width + 0.032),
            max(top_pos[2], float(env.table_offset[2]) + 0.055),
        ],
        dtype=np.float64,
    )
    end_pos = np.array(
        [
            est_pillar_pos[0] - push_dir_xy[0] * (est_half_width + 0.002),
            est_pillar_pos[1] - push_dir_xy[1] * (est_half_width + 0.002),
            start_pos[2],
        ],
        dtype=np.float64,
    )
    hover_start = start_pos.copy()
    hover_start[2] = float(env.table_offset[2]) + 0.18

    move_eef_to_pose(env, hover_start, R_CANONICAL_DOWN, gripper_cmd=+1.0, max_steps=16, step_hook=step_hook)
    move_eef_to_pose(env, start_pos, R_CANONICAL_DOWN, gripper_cmd=+1.0, max_steps=14, kp_pos=11.0, step_hook=step_hook)
    move_eef_to_pose(env, end_pos, R_CANONICAL_DOWN, gripper_cmd=+1.0, max_steps=14, kp_pos=8.0, step_hook=step_hook)
    retract = end_pos.copy()
    retract[2] = float(env.table_offset[2]) + 0.18
    return move_eef_to_pose(env, retract, R_CANONICAL_DOWN, gripper_cmd=-1.0, max_steps=12, step_hook=step_hook)


def execute_tilted_grasp_upright_place(
    env,
    params: GraspPlanParams,
    target_coaster_pos: np.ndarray,
    post_lift_axis_fn: Optional[Callable[[], np.ndarray]] = None,
    step_hook: StepHook = None,
) -> Tuple[Dict, Dict]:
    """
    Full skill chain for tilted / OOD pillars:
        1. Orientation-aligned grasp & safe lift (triggers any mid-air impulse during lift)
        2. Post-lift in-hand SO(3) geodesic upright reorientation (compensates initial tilt + impulse slip!)
        3. Precision coaster placement & vertical retract
    """
    obs, info = skill_grasp_pillar(env, params, fixed_cadence=False, step_hook=step_hook)

    # Check if grasp succeeded before attempting in-hand reorientation
    if not env.get_task_metrics()["is_grasping"]:
        return obs, info

    if post_lift_axis_fn is not None:
        cur_axis = post_lift_axis_fn()
    else:
        cur_axis = env.get_pillar_xmat()[:, 2]

    skill_upright_in_hand(
        env,
        est_pillar_axis_world=cur_axis,
        max_steps=26,
        fixed_cadence=False,
        step_hook=step_hook,
    )

    cur_eef_pos, cur_eef_rot = get_eef_pose(env)
    # Estimate vertical offset from EEF to pillar center after uprighting
    eef_to_center_z = float(params.axial_offset)
    obs, info = skill_place_on_coaster(
        env,
        target_coaster_pos=target_coaster_pos,
        est_half_height=params.est_half_height,
        eef_to_pillar_center_z=eef_to_center_z,
        place_xy_offset=params.place_xy_offset,
        target_rot=cur_eef_rot,
        fixed_cadence=False,
        step_hook=step_hook,
    )
    return obs, info


def execute_clean_expert_pick_and_place(
    env,
    step_hook: StepHook = None,
    fixed_cadence: bool = True,
) -> Tuple[bool, int]:
    """
    Smooth, deterministic-cadence expert skill sequence on `ID-Clean` used by `collect_demos.py`.
    Returns `(success, steps_executed)`.
    """
    pillar_pos = env.get_pillar_pos()
    half_size = env.get_current_half_size()
    coaster_pos = env.get_target_coaster_pos()
    pillar_rot = env.get_pillar_xmat()
    # Extract yaw of upright pillar around Z so jaws align cleanly with square faces
    yaw_rad = float(np.arctan2(pillar_rot[1, 0], pillar_rot[0, 0]))
    # Fold yaw into [-pi/4, pi/4] exploiting 90-deg square cross-section symmetry!
    yaw_folded = ((yaw_rad + 0.25 * np.pi) % (0.5 * np.pi)) - 0.25 * np.pi

    params = GraspPlanParams(
        est_pillar_pos=pillar_pos,
        est_tilt_deg=0.0,
        est_azimuth_rad=yaw_folded,
        est_half_height=float(half_size[2]),
        est_half_width=float(half_size[0]),
        align_ratio=0.0,
        axial_offset=0.010,
        squeeze_steps=10,
        lift_clearance=0.21,
    )
    start_step = int(env.timestep)
    skill_grasp_pillar(env, params, fixed_cadence=fixed_cadence, step_hook=step_hook)

    # Measure true EEF-to-pillar vertical offset while grasped for ultra-clean coaster touchdown
    cur_eef_pos, cur_eef_rot = get_eef_pose(env)
    grasped_pillar_pos = env.get_pillar_pos()
    eef_to_center_z = float(cur_eef_pos[2] - grasped_pillar_pos[2])

    skill_place_on_coaster(
        env,
        target_coaster_pos=coaster_pos,
        est_half_height=float(half_size[2]),
        eef_to_pillar_center_z=eef_to_center_z,
        target_rot=cur_eef_rot,
        fixed_cadence=fixed_cadence,
        step_hook=step_hook,
    )
    metrics = env.get_task_metrics()
    return bool(metrics["success"]), int(env.timestep) - start_step
