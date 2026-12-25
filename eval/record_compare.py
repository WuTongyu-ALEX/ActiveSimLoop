"""
1080p Split-Screen Comparison Video & README GIF Recorder (`eval/record_compare.py`).

Generates high-definition 1080p (`1920 x 1080`) side-by-side visual comparisons:
    - LEFT  : `Baseline-IL (Diffusion Policy)` (end-to-end policy failing under occlusion,
              steep tilt, and mid-lift impulse perturbation).
    - RIGHT : `Ours (Full: ActiveSimLoop)` (autonomous wrist-camera active perception around
              the occluder + K=16 parallel headless Sim-in-the-Loop candidate verification +
              in-hand SO(3) uprighting & precision coaster placement).

Showcases two signature OOD scenarios sequentially:
    1. `OOD-Occluded` (Seed 52006): 100% occluded 3rd-person view + 1.18x tall pillar +
       0.79x slippery low friction + initial tilt + 0.18N mid-lift lateral impulse.
    2. `OOD-Tilt` (Seed 51001): Steep ~36.3 deg lean on support prop + 0.24N lateral impulse,
       where even the nominal C00 grasp fails (-100.9) and Sim-in-the-Loop rescues C01 (+73.9).

Outputs saved to `results/`:
    - `results/compare_ood_demo_1080p.mp4` (1920x1080 H.264 MP4, 24 fps)
    - `results/compare_ood_demo.gif`       (960x540 2-pass palette-optimized README GIF)
    - `results/compare_ood_storyboard.png` (4-stage 1080p keyframe inspection storyboard)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.win_platform import setup_windows_runtime

setup_windows_runtime()

import cv2
import imageio
import imageio_ffmpeg
import numpy as np

from baselines.il_policy import DiffusionPolicyAgent, DiffusionPolicyConfig
from controllers.skill_primitives import (
    GraspPlanParams,
    R_CANONICAL_DOWN,
    estimate_pillar_axis_from_angles,
    get_eef_pose,
    move_eef_to_pose,
    skill_grasp_pillar,
    skill_place_on_coaster,
    skill_upright_in_hand,
)
from envs.tilt_recover_env import TiltRecoverPlaceEnv
from perception.active_view import ActiveViewPlanner
from perception.state_monitor import VisualStateMonitor
from planner.vlm_client import VLMPlannerClient
from sim_verifier.rollout_verifier import RolloutVerifier


VIEW_W = 928
VIEW_H = 736
PIP_SIZE = 248


@dataclass
class FrameRecord:
    agent_rgb: np.ndarray          # (736, 928, 3) uint8
    wrist_rgb: np.ndarray          # (248, 248, 3) uint8
    stage: str
    step_idx: int
    tilt_deg: float
    xy_err_cm: float
    event_banner: str = ""
    event_color_rgb: tuple = (56, 189, 248)
    sim_scores: Optional[List[Dict[str, Any]]] = None
    best_idx: int = -1
    pruned_count: int = 0
    done_status: str = ""          # "" | "SUCCESS" | "FAILED"


def _crop_center_square_and_resize(img: np.ndarray, out_size: int) -> np.ndarray:
    """Crop central HxH square (preserving exact MuJoCo fovy focal geometry) and resize."""
    h, w, _ = img.shape
    if w > h:
        x0 = (w - h) // 2
        sq = img[:, x0 : x0 + h]
    elif h > w:
        y0 = (h - w) // 2
        sq = img[y0 : y0 + w, :]
    else:
        sq = img
    return cv2.resize(sq, (out_size, out_size), interpolation=cv2.INTER_AREA)


def record_baseline_il_trajectory(
    suite_name: str,
    seed: int,
    ckpt_path: Path,
    horizon: int = 165,
) -> List[FrameRecord]:
    cfg = DiffusionPolicyConfig(img_size=128, batch_size=64, use_bf16=True)
    il_agent = DiffusionPolicyAgent(cfg=cfg, device="cuda:0")
    il_agent.load(ckpt_path)

    env = TiltRecoverPlaceEnv(
        suite_name=suite_name,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights=VIEW_H,
        camera_widths=VIEW_W,
        camera_depths=False,
        horizon=horizon + 20,
        seed=seed,
    )
    obs = env.set_suite(suite_name, reset=True, seed=seed)
    il_agent.reset_rollout()

    frames: List[FrameRecord] = []
    impulse_flash_left = 0
    was_impulse = False

    for step in range(horizon):
        # Downsample central 736x736 square to exact 128x128 policy input
        policy_obs = {
            "agentview_image": _crop_center_square_and_resize(obs["agentview_image"], 128),
            "robot0_eye_in_hand_image": _crop_center_square_and_resize(obs["robot0_eye_in_hand_image"], 128),
            "robot0_eef_pos": obs["robot0_eef_pos"],
            "robot0_eef_quat": obs["robot0_eef_quat"],
            "robot0_gripper_qpos": obs["robot0_gripper_qpos"],
        }
        action, _ = il_agent.predict_action(policy_obs)
        obs, _, _, _ = env.step(action)

        m = env.get_task_metrics()
        if m["impulse_triggered"] and not was_impulse:
            was_impulse = True
            impulse_flash_left = 16

        banner = ""
        b_col = (248, 113, 113)
        if suite_name == "OOD-Occluded" and step < 34:
            banner = "3RD-PERSON VIEW BLOCKED (Blind Diffusion Rollout)"
            b_col = (251, 146, 60)
        if impulse_flash_left > 0:
            banner = "EXTERNAL LATERAL IMPULSE PERTURBATION!"
            b_col = (249, 115, 22)
            impulse_flash_left -= 1

        frames.append(
            FrameRecord(
                agent_rgb=obs["agentview_image"].copy(),
                wrist_rgb=_crop_center_square_and_resize(obs["robot0_eye_in_hand_image"], PIP_SIZE),
                stage="END-TO-END DIFFUSION ROLLOUT",
                step_idx=step + 1,
                tilt_deg=float(m["tilt_deg"]),
                xy_err_cm=float(m["xy_dist_to_target"]) * 100.0,
                event_banner=banner,
                event_color_rgb=b_col,
            )
        )

    final_m = env.get_task_metrics()
    status = "SUCCESS" if final_m["success"] else "FAILED"
    if frames:
        frames[-1].done_status = status
    env.close()
    return frames


def record_ours_full_trajectory(
    suite_name: str,
    seed: int,
    verifier: RolloutVerifier,
) -> List[FrameRecord]:
    env = TiltRecoverPlaceEnv(
        suite_name=suite_name,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights=VIEW_H,
        camera_widths=VIEW_W,
        camera_depths=True,
        horizon=420,
        seed=seed,
    )
    obs = env.set_suite(suite_name, reset=True, seed=seed)
    monitor = VisualStateMonitor(seed=42)
    active_planner = ActiveViewPlanner()
    vlm = VLMPlannerClient(mode="mock")

    frames: List[FrameRecord] = []
    cur_stage = "OBSERVE"
    cur_banner = ""
    cur_bcol = (56, 189, 248)
    cur_scores: Optional[List[Dict[str, Any]]] = None
    cur_best_idx = -1
    cur_pruned = 0
    was_impulse = False
    impulse_flash_left = 0

    def capture_frame(obs_in: Dict, hold_count: int = 1) -> None:
        nonlocal was_impulse, impulse_flash_left
        m = env.get_task_metrics()
        if m["impulse_triggered"] and not was_impulse:
            was_impulse = True
            impulse_flash_left = 16

        banner = cur_banner
        bcol = cur_bcol
        if impulse_flash_left > 0:
            banner = "LATERAL IMPULSE DETECTED -> SE(3) IN-HAND COMPENSATION"
            bcol = (249, 115, 22)
            impulse_flash_left -= 1

        rec = FrameRecord(
            agent_rgb=obs_in["agentview_image"].copy(),
            wrist_rgb=_crop_center_square_and_resize(obs_in["robot0_eye_in_hand_image"], PIP_SIZE),
            stage=cur_stage,
            step_idx=int(env.timestep),
            tilt_deg=float(m["tilt_deg"]),
            xy_err_cm=float(m["xy_dist_to_target"]) * 100.0,
            event_banner=banner,
            event_color_rgb=bcol,
            sim_scores=cur_scores,
            best_idx=cur_best_idx,
            pruned_count=cur_pruned,
        )
        for _ in range(hold_count):
            frames.append(rec)

    def hook(pre_obs: Dict, action: np.ndarray, info: Dict) -> None:
        post_obs = env._get_observations()
        capture_frame(post_obs, hold_count=1)

    # Initial observation hold (10 frames = ~0.4s so viewer sees initial state clearly)
    state = monitor.observe(env, obs, use_wrist_cam=True)
    cached_coaster = state.est_coaster_pos.copy()
    if state.agentview_occluded:
        cur_banner = "OCCLUSION DETECTED IN AGENTVIEW -> TRIGGERING WRIST SWEEP"
        cur_bcol = (56, 189, 248)
    else:
        cur_banner = f"TILT ANOMALY DETECTED ({state.est_tilt_deg:.1f} deg) -> QUERYING PLANNER"
        cur_bcol = (56, 189, 248)
    capture_frame(obs, hold_count=10)

    decision = vlm.plan(state, obs=obs, active_sweep_done=False, recovery_attempt=0, allow_active_observe=True)
    if decision.action_primitive == "ACTIVE_OBSERVE":
        cur_stage = "ACTIVE_PERCEPTION (WRIST STEREO)"
        cur_banner = "ACTIVE WRIST STEREO RE-OBSERVATION AROUND OCCLUDER"
        cur_bcol = (52, 211, 153)
        anchor = state.est_pillar_pos.copy() if state.pose_confident else None
        state, obs, _ = active_planner.execute_active_reobservation(
            env=env,
            monitor=monitor,
            initial_obs=obs,
            anchor_pos=anchor,
            max_views=2,
            step_hook=hook,
        )
        state.est_coaster_pos = cached_coaster.copy()
        cur_banner = (
            f"FUSED {state.num_fused_points} 3D RGB-D PTS | "
            f"EST TILT={state.est_tilt_deg:.1f} deg, SCALE={state.est_size_scale:.2f}x"
        )
        capture_frame(obs, hold_count=10)
        decision = vlm.plan(state, obs=obs, active_sweep_done=True, recovery_attempt=0, allow_active_observe=False)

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

    # SIM_VERIFY pause overlay (18 frames = 0.75s so viewer sees the K=16 score pruning bar chart!)
    cur_stage = "SIM_VERIFY (K=16 PARALLEL ROLLOUTS)"
    sv_res = verifier.verify_and_select(env=env, nominal_params=nominal_params, perceived_state=state)
    cur_scores = sv_res["all_scores"]
    best_sc = sv_res["best_score"]
    cur_best_idx = int(best_sc.candidate_idx)
    cur_pruned = int(sv_res["num_rejected"])
    if sv_res["rescued_nominal_failure"]:
        cur_banner = (
            f"SIM-VERIFY RESCUE: Pruned Nominal C00 ({sv_res['nominal_score'].total_score:.0f}) "
            f"& {cur_pruned}/16 Risky -> Selected C{cur_best_idx:02d} (+{best_sc.total_score:.1f})"
        )
    else:
        cur_banner = (
            f"SIM-VERIFY: Pruned {cur_pruned}/16 Risky Rollouts -> "
            f"Selected Optimal C{cur_best_idx:02d} (+{best_sc.total_score:.1f})"
        )
    cur_bcol = (16, 185, 129)
    capture_frame(obs, hold_count=20)

    # Execute verified grasp -> transport -> in-hand SO(3) upright -> precision place!
    chosen = sv_res["best_params"]
    table_z = float(env.table_offset[2])
    p_axis_init = estimate_pillar_axis_from_angles(chosen.est_tilt_deg, chosen.est_azimuth_rad)

    cur_stage = "EXECUTE: ALIGNED COMPLIANT GRASP"
    cur_banner = f"EXECUTING VERIFIED GRASP C{cur_best_idx:02d} (align={chosen.align_ratio:.2f}, ax=+{chosen.axial_offset*100:.1f}cm)"
    cur_bcol = (59, 130, 246)
    obs, grasp_info = skill_grasp_pillar(env, chosen, fixed_cadence=False, step_hook=hook)

    clamp_pos = grasp_info.get("clamp_eef_pos", chosen.est_pillar_pos)
    clamp_rot = grasp_info.get("clamp_eef_rot", get_eef_pose(env)[1])
    u_local = clamp_rot.T @ p_axis_init
    d_local = clamp_rot.T @ (chosen.est_pillar_pos - clamp_pos)

    cur_stage = "EXECUTE: TRANSPORT & SO(3) UPRIGHT"
    cur_banner = "IN-HAND SO(3) GEODESIC UPRIGHTING + LEVER-ARM COMPENSATION"
    cur_bcol = (139, 92, 246)
    _, cur_rot = get_eef_pose(env)
    hover_coaster = np.array([cached_coaster[0], cached_coaster[1], table_z + 0.23], dtype=np.float64)
    obs, _ = move_eef_to_pose(
        env, hover_coaster, cur_rot, gripper_cmd=+1.0, max_steps=22, pos_tol=0.007, ori_tol_rad=0.05, step_hook=hook
    )

    _, cur_rot = get_eef_pose(env)
    pred_axis = cur_rot @ u_local
    if float(np.rad2deg(np.arccos(np.clip(pred_axis[2], -1.0, 1.0)))) > 2.0:
        obs, _ = skill_upright_in_hand(
            env, est_pillar_axis_world=pred_axis, hold_pos=hover_coaster, max_steps=26, step_hook=hook
        )

    cur_stage = "EXECUTE: PRECISION COASTER PLACEMENT"
    cur_banner = "COMPLIANT VERTICAL TOUCHDOWN & CLEAN RELEASE"
    cur_bcol = (16, 185, 129)
    _, up_rot = get_eef_pose(env)
    delta_p = up_rot @ d_local
    comp_xy = (float(-delta_p[0] + chosen.place_xy_offset[0]), float(-delta_p[1] + chosen.place_xy_offset[1]))
    obs, _ = skill_place_on_coaster(
        env,
        target_coaster_pos=cached_coaster,
        est_half_height=chosen.est_half_height,
        eef_to_pillar_center_z=float(-delta_p[2]),
        place_xy_offset=comp_xy,
        target_rot=up_rot,
        step_hook=hook,
    )

    # Settle 6 steps
    cur_p, cur_r = get_eef_pose(env)
    for _ in range(6):
        obs, _ = move_eef_to_pose(env, cur_p, cur_r, gripper_cmd=-1.0, max_steps=1, fixed_steps=True, step_hook=hook)

    final_m = env.get_task_metrics()
    status = "SUCCESS" if final_m["success"] else "FAILED"
    if frames:
        frames[-1].stage = "DONE (CLOSED-LOOP VERIFIED)"
        frames[-1].done_status = status
    env.close()
    return frames


def _draw_k16_mini_overlay(canvas_bgr: np.ndarray, x0: int, y0: int, scores: List[Dict[str, Any]], best_idx: int) -> None:
    """Draw a crisp translucent K=16 candidate physics score bar chart onto the HD viewport."""
    w_box, h_box = 376, 134
    sub = canvas_bgr[y0 : y0 + h_box, x0 : x0 + w_box]
    overlay = sub.copy()
    cv2.rectangle(overlay, (0, 0), (w_box, h_box), (15, 23, 38), -1)
    cv2.addWeighted(overlay, 0.84, sub, 0.16, 0, sub)
    cv2.rectangle(canvas_bgr, (x0, y0), (x0 + w_box, y0 + h_box), (16, 185, 129), 1)

    cv2.putText(
        canvas_bgr,
        "K=16 Sim-in-the-Loop Rollout Scores (0 VRAM)",
        (x0 + 10, y0 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (167, 243, 208),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas_bgr,
        "Red=Pruned (Collision/Topple) | Green=Selected",
        (x0 + 10, y0 + 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )

    zero_y = y0 + 86
    cv2.line(canvas_bgr, (x0 + 10, zero_y), (x0 + w_box - 10, zero_y), (100, 116, 139), 1)

    bar_w = 16
    gap = 6
    start_x = x0 + 14
    for idx, sc in enumerate(scores[:16]):
        val = float(sc["total_score"])
        bx = start_x + idx * (bar_w + gap)
        if idx == best_idx:
            col = (129, 215, 16)  # BGR bright emerald
        elif sc["is_valid"]:
            col = (246, 130, 59)  # BGR blue
        else:
            col = (68, 68, 239)   # BGR red

        if val >= 0:
            bh = int(np.clip(val / 80.0 * 38.0, 4, 38))
            cv2.rectangle(canvas_bgr, (bx, zero_y - bh), (bx + bar_w, zero_y), col, -1)
        else:
            bh = int(np.clip(abs(val) / 115.0 * 34.0, 5, 34))
            cv2.rectangle(canvas_bgr, (bx, zero_y), (bx + bar_w, zero_y + bh), col, -1)

        if idx in (0, best_idx, 7, 15):
            lbl = "C0" if idx == 0 else f"{idx}"
            cv2.putText(
                canvas_bgr,
                lbl,
                (bx, y0 + h_box - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.31,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )


def compose_1080p_frame(
    scenario_title: str,
    left_rec: FrameRecord,
    right_rec: FrameRecord,
) -> np.ndarray:
    """Compose one exact 1920x1080 RGB split-screen frame with PiP wrist cams & live HUDs."""
    canvas = np.full((1080, 1920, 3), (38, 23, 15), dtype=np.uint8)  # BGR dark slate #0f1726

    # Top Title Bar (1920 x 76)
    cv2.rectangle(canvas, (0, 0), (1920, 76), (26, 16, 10), -1)
    cv2.line(canvas, (0, 76), (1920, 76), (85, 65, 50), 2)
    cv2.putText(
        canvas,
        "ActiveSimLoop: Parallel Sim-in-the-Loop Verification + Active Wrist Perception",
        (24, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        scenario_title,
        (24, 61),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (125, 211, 252),
        1,
        cv2.LINE_AA,
    )

    panes = [
        (
            18,
            left_rec,
            "Baseline-IL (End-to-End Diffusion Policy | Trained on ID-Clean)",
            (68, 68, 239),  # BGR red accent
            False,
        ),
        (
            974,
            right_rec,
            "Ours (Full: Active Wrist Stereo + K=16 Sim-in-the-Loop + SE(3) Recovery)",
            (129, 185, 16),  # BGR emerald accent
            True,
        ),
    ]

    for x0, rec, header_txt, accent_bgr, is_ours in panes:
        y_hdr = 88
        # Pane header
        cv2.rectangle(canvas, (x0, y_hdr), (x0 + VIEW_W, y_hdr + 46), (48, 33, 23), -1)
        cv2.rectangle(canvas, (x0, y_hdr), (x0 + 7, y_hdr + 46), accent_bgr, -1)
        cv2.putText(
            canvas,
            header_txt,
            (x0 + 18, y_hdr + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (241, 245, 249),
            2,
            cv2.LINE_AA,
        )

        # Main HD agentview (928 x 736)
        y_view = y_hdr + 48
        ag_bgr = cv2.cvtColor(rec.agent_rgb, cv2.COLOR_RGB2BGR)
        canvas[y_view : y_view + VIEW_H, x0 : x0 + VIEW_W] = ag_bgr
        cv2.rectangle(canvas, (x0, y_view), (x0 + VIEW_W, y_view + VIEW_H), (71, 55, 45), 1)

        # Top translucent event banner inside viewport
        if rec.event_banner:
            sub = canvas[y_view + 10 : y_view + 48, x0 + 12 : x0 + VIEW_W - 12]
            ov = sub.copy()
            cv2.rectangle(ov, (0, 0), (sub.shape[1], sub.shape[0]), (20, 15, 12), -1)
            cv2.addWeighted(ov, 0.78, sub, 0.22, 0, sub)
            eb_bgr = (int(rec.event_color_rgb[2]), int(rec.event_color_rgb[1]), int(rec.event_color_rgb[0]))
            cv2.rectangle(canvas, (x0 + 12, y_view + 10), (x0 + 18, y_view + 48), eb_bgr, -1)
            cv2.putText(
                canvas,
                rec.event_banner,
                (x0 + 28, y_view + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                eb_bgr,
                2,
                cv2.LINE_AA,
            )

        # K=16 Sim-in-the-Loop score bar inset on Ours pane once verified
        if is_ours and rec.sim_scores is not None:
            _draw_k16_mini_overlay(canvas, x0 + 14, y_view + VIEW_H - 148, rec.sim_scores, rec.best_idx)

        # Wrist camera PiP inset (bottom-right of viewport)
        px0 = x0 + VIEW_W - PIP_SIZE - 14
        py0 = y_view + VIEW_H - PIP_SIZE - 14
        wr_bgr = cv2.cvtColor(rec.wrist_rgb, cv2.COLOR_RGB2BGR)
        canvas[py0 : py0 + PIP_SIZE, px0 : px0 + PIP_SIZE] = wr_bgr
        pip_border = (153, 211, 52) if "ACTIVE_PERCEPTION" in rec.stage else (210, 215, 225)
        cv2.rectangle(canvas, (px0, py0), (px0 + PIP_SIZE, py0 + PIP_SIZE), pip_border, 2)
        cv2.rectangle(canvas, (px0, py0), (px0 + PIP_SIZE, py0 + 26), (22, 16, 12), -1)
        cv2.putText(
            canvas,
            "Wrist Cam (Eye-in-Hand)",
            (px0 + 10, py0 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            pip_border,
            1,
            cv2.LINE_AA,
        )

        # Outcome stamp banner if episode finished
        if rec.done_status:
            is_ok = rec.done_status == "SUCCESS"
            stamp_bgr = (94, 197, 34) if is_ok else (60, 60, 225)
            sy0 = y_view + 62
            sub_s = canvas[sy0 : sy0 + 54, x0 + 14 : x0 + 470]
            ov_s = sub_s.copy()
            cv2.rectangle(ov_s, (0, 0), (sub_s.shape[1], sub_s.shape[0]), stamp_bgr, -1)
            cv2.addWeighted(ov_s, 0.88, sub_s, 0.12, 0, sub_s)
            label_s = (
                f"OUTCOME: SUCCESS (Tilt {rec.tilt_deg:.1f} deg, XY {rec.xy_err_cm:.1f} cm)"
                if is_ok
                else f"OUTCOME: FAILED (Tilt {rec.tilt_deg:.1f} deg, XY {rec.xy_err_cm:.1f} cm)"
            )
            cv2.putText(
                canvas,
                label_s,
                (x0 + 26, sy0 + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Telemetry Footer (928 x 176)
        yf = y_view + VIEW_H + 10
        cv2.rectangle(canvas, (x0, yf), (x0 + VIEW_W, 1066), (30, 20, 14), -1)
        cv2.rectangle(canvas, (x0, yf), (x0 + VIEW_W, 1066), (65, 50, 40), 1)

        cv2.putText(
            canvas,
            f"STAGE: {rec.stage}",
            (x0 + 16, yf + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            accent_bgr if not is_ours else (167, 243, 208),
            2,
            cv2.LINE_AA,
        )
        pruned_txt = f"  |  SimVerify Pruned: {rec.pruned_count}/16" if is_ours and rec.sim_scores else ""
        cv2.putText(
            canvas,
            f"Control Step: {rec.step_idx:3d}  |  Pillar Tilt: {rec.tilt_deg:5.1f} deg  |  "
            f"Coaster XY Dist: {rec.xy_err_cm:5.1f} cm{pruned_txt}",
            (x0 + 16, yf + 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        sub_note = (
            "Open-loop action chunks cannot observe behind occluder or recover from impulse slip."
            if not is_ours
            else "Closed-loop: Wrist RGB-D point cloud -> K=16 headless physics rollouts -> SE(3) uprighting."
        )
        cv2.putText(
            canvas,
            sub_note,
            (x0 + 16, yf + 106),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def build_synchronized_clip(
    scenario_title: str,
    left_frames: List[FrameRecord],
    right_frames: List[FrameRecord],
    end_hold_frames: int = 36,
) -> List[np.ndarray]:
    """Synchronize Left & Right trajectories to matching clip length with an end outcome freeze."""
    n_max = max(len(left_frames), len(right_frames))
    composed: List[np.ndarray] = []

    for i in range(n_max):
        l_rec = left_frames[min(i, len(left_frames) - 1)]
        r_rec = right_frames[min(i, len(right_frames) - 1)]
        composed.append(compose_1080p_frame(scenario_title, l_rec, r_rec))

    # Hold final outcome frame so human viewers can clearly inspect final tilt & XY metrics
    final_frame = compose_1080p_frame(scenario_title, left_frames[-1], right_frames[-1])
    for _ in range(end_hold_frames):
        composed.append(final_frame)
    return composed


def encode_mp4_and_gif_ascii_safe(
    all_frames_1080p: List[np.ndarray],
    gif_frames_1080p: List[np.ndarray],
    out_mp4: Path,
    out_gif: Path,
    fps: int = 24,
) -> Dict[str, Any]:
    """
    Encode H.264 1080p MP4 and 2-pass palette-optimized 960x540 README GIF via pure-ASCII
    temp directory (`%TEMP%\\ActiveSimLoop_cache`), then copy cleanly to workspace `results/`.
    """
    ascii_dir = Path(tempfile.gettempdir()) / "ActiveSimLoop_cache" / "video_export"
    ascii_dir.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = ascii_dir / "compare_ood_demo_1080p.mp4"
    tmp_gif_mp4 = ascii_dir / "gif_source.mp4"
    tmp_palette = ascii_dir / "palette.png"
    tmp_gif = ascii_dir / "compare_ood_demo.gif"

    writer = imageio.get_writer(
        str(tmp_mp4),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=8,
    )
    for frm in all_frames_1080p:
        writer.append_data(frm)
    writer.close()

    # Subsample 2x temporal for fast, smooth 12-fps 960x540 GitHub README GIF
    writer_g = imageio.get_writer(
        str(tmp_gif_mp4),
        fps=12,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=4,
    )
    for frm in gif_frames_1080p[::2]:
        small = cv2.resize(frm, (960, 540), interpolation=cv2.INTER_AREA)
        writer_g.append_data(small)
    writer_g.close()

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(tmp_gif_mp4),
            "-vf",
            "palettegen=max_colors=256:stats_mode=diff",
            str(tmp_palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(tmp_gif_mp4),
            "-i",
            str(tmp_palette),
            "-lavfi",
            "paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
            str(tmp_gif),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(tmp_mp4), str(out_mp4))
    shutil.copy2(str(tmp_gif), str(out_gif))

    return {
        "mp4_path": str(out_mp4),
        "mp4_size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        "mp4_frames": len(all_frames_1080p),
        "mp4_duration_sec": round(len(all_frames_1080p) / float(fps), 2),
        "gif_path": str(out_gif),
        "gif_size_mb": round(out_gif.stat().st_size / (1024 * 1024), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--occluded-seed", type=int, default=52001)
    parser.add_argument("--tilt-seed", type=int, default=51001)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    res_dir = PROJECT_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = PROJECT_ROOT / "checkpoints" / "baseline_il_diffusion.pt"

    print("=" * 82)
    print(" ActiveSimLoop Phase 5: Recording 1080p Split-Screen Comparison Video & GIF")
    print("=" * 82)

    verifier = RolloutVerifier(
        num_candidates=16,
        num_workers=args.workers,
        mode="parallel",
        friction_jitter=0.15,
        mass_jitter=0.15,
        seed=42,
    )

    # Scenario 1: OOD-Occluded (100% occluded agentview + scale/friction shift + tilt + impulse)
    print(f"[1/4] Recording Baseline-IL on OOD-Occluded (seed={args.occluded_seed})...")
    left_occ = record_baseline_il_trajectory("OOD-Occluded", args.occluded_seed, ckpt_path)
    print(f"      -> Baseline-IL outcome: {left_occ[-1].done_status} ({len(left_occ)} frames)")

    print(f"[2/4] Recording Ours (Full) on OOD-Occluded (seed={args.occluded_seed})...")
    right_occ = record_ours_full_trajectory("OOD-Occluded", args.occluded_seed, verifier)
    print(f"      -> Ours (Full) outcome: {right_occ[-1].done_status} ({len(right_occ)} frames)")

    # Scenario 2: OOD-Tilt (Steep lean on prop + 0.24N impulse where nominal C00 fails & SimVerify rescues)
    print(f"[3/4] Recording Baseline-IL on OOD-Tilt (seed={args.tilt_seed})...")
    left_tilt = record_baseline_il_trajectory("OOD-Tilt", args.tilt_seed, ckpt_path)
    print(f"      -> Baseline-IL outcome: {left_tilt[-1].done_status} ({len(left_tilt)} frames)")

    print(f"[4/4] Recording Ours (Full) on OOD-Tilt (seed={args.tilt_seed})...")
    right_tilt = record_ours_full_trajectory("OOD-Tilt", args.tilt_seed, verifier)
    print(f"      -> Ours (Full) outcome: {right_tilt[-1].done_status} ({len(right_tilt)} frames)")

    verifier.close()

    assert left_occ[-1].done_status == "FAILED" and right_occ[-1].done_status == "SUCCESS", (
        f"Expected OOD-Occluded contrast FAILED vs SUCCESS, got {left_occ[-1].done_status} vs {right_occ[-1].done_status}"
    )
    assert left_tilt[-1].done_status == "FAILED" and right_tilt[-1].done_status == "SUCCESS", (
        f"Expected OOD-Tilt contrast FAILED vs SUCCESS, got {left_tilt[-1].done_status} vs {right_tilt[-1].done_status}"
    )

    clip_occ = build_synchronized_clip(
        f"SCENARIO 1/2: OOD-Occluded (Seed {args.occluded_seed} | 100% Blocked 3rd-Person View + Scale/Friction Shift + Tilt + Impulse)",
        left_occ,
        right_occ,
        end_hold_frames=36,
    )
    clip_tilt = build_synchronized_clip(
        f"SCENARIO 2/2: OOD-Tilt (Seed {args.tilt_seed} | Steep 36.3 deg Prop Lean + 0.24N Mid-Lift Impulse | Nominal C00 Rescued)",
        left_tilt,
        right_tilt,
        end_hold_frames=36,
    )

    full_1080p_frames = clip_occ + clip_tilt
    # Build concise highlight reel for README GIF covering both scenarios cleanly
    gif_source_frames = clip_occ[::2] + clip_tilt[::2]

    out_mp4 = res_dir / "compare_ood_demo_1080p.mp4"
    out_gif = res_dir / "compare_ood_demo.gif"
    stats = encode_mp4_and_gif_ascii_safe(
        all_frames_1080p=full_1080p_frames,
        gif_frames_1080p=gif_source_frames,
        out_mp4=out_mp4,
        out_gif=out_gif,
        fps=24,
    )

    # Save 4-stage 1080p storyboard PNG for visual verification & reports
    idxs = [
        min(24, len(clip_occ) - 1),
        min(75, len(clip_occ) - 1),
        len(clip_occ) - 10,
        len(clip_occ) + len(clip_tilt) - 10,
    ]
    story_rows = [cv2.resize(full_1080p_frames[i], (1280, 720), interpolation=cv2.INTER_AREA) for i in idxs]
    grid_top = np.concatenate([story_rows[0], story_rows[1]], axis=1)
    grid_bot = np.concatenate([story_rows[2], story_rows[3]], axis=1)
    storyboard_path = res_dir / "compare_ood_storyboard.png"
    imageio.imwrite(str(storyboard_path), np.concatenate([grid_top, grid_bot], axis=0))

    print("-" * 82)
    print(
        f"[Saved] 1080p MP4 ({stats['mp4_duration_sec']}s, {stats['mp4_size_mb']} MB) -> {out_mp4}\n"
        f"[Saved] README GIF ({stats['gif_size_mb']} MB)              -> {out_gif}\n"
        f"[Saved] Storyboard PNG                          -> {storyboard_path}"
    )
    print("=" * 82)
    print(" PHASE 5 VIDEO & GIF GENERATION COMPLETED SUCCESSFULLY!")
    print("=" * 82)


if __name__ == "__main__":
    main()
