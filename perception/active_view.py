"""
Wrist-Camera Active Exploration Viewpoint Planner (`perception/active_view.py`).

When 3rd-person `agentview` is occluded or single-view tilt uncertainty is high,
generates collision-free Eye-in-Hand stereo exploration viewpoints on the unobstructed
`-X / +-Y / +Z` hemisphere using the calibrated Panda Hand-Eye transform `T_{eef->cam}`,
moves the wrist camera to re-observe, and fuses multi-view RGB-D point clouds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from controllers.skill_primitives import build_lookat_wrist_orientation, move_eef_to_pose
from perception.state_monitor import DEFAULT_PICKUP_PRIOR, PerceivedState, VisualStateMonitor

StepHook = Optional[Callable[[Dict, np.ndarray, Dict], None]]

# Calibrated rigid offset from Panda `grip_site` (`ref_pos`) to `robot0_eye_in_hand` optical center
# expressed in EEF local frame: +5.0 cm along local Y, -9.7 cm along local Z (+9.7 cm world Z when pointing down)
HAND_EYE_OFFSET_LOCAL = np.array([0.0, 0.050, -0.097], dtype=np.float64)


@dataclass
class ActiveViewCandidate:
    name: str
    cam_pos_world: np.ndarray
    look_target_world: np.ndarray
    expected_info_gain: float


class ActiveViewPlanner:
    """Next-Best-View (NBV) wrist camera exploration planner around visual occluders."""

    def __init__(self, clearance_z_above_table: float = 0.285):
        self.clearance_z_above_table = clearance_z_above_table

    def generate_exploration_views(
        self,
        anchor_pos: Optional[np.ndarray] = None,
        table_z: float = 0.80,
    ) -> List[ActiveViewCandidate]:
        """
        Generate stereo oblique wrist-camera viewpoints on the unobstructed `-X` hemisphere
        (strictly `x <= -0.10`, well clear of the `+0.17` occluder panel) maximizing stereo
        baseline across `-Y` and `+Y` to observe both the Red body and Gold top cap.
        """
        if anchor_pos is None:
            look_pt = np.array([DEFAULT_PICKUP_PRIOR[0], DEFAULT_PICKUP_PRIOR[1], table_z + 0.045], dtype=np.float64)
        else:
            look_pt = np.array([anchor_pos[0], anchor_pos[1], max(table_z + 0.04, anchor_pos[2])], dtype=np.float64)

        cam_z = table_z + self.clearance_z_above_table
        ax, ay = float(look_pt[0]), float(look_pt[1])

        candidates = [
            ActiveViewCandidate(
                name="rear_oblique_stereo",
                cam_pos_world=np.array([min(-0.10, ax - 0.095), np.clip(ay - 0.015, -0.20, 0.20), cam_z], dtype=np.float64),
                look_target_world=look_pt,
                expected_info_gain=0.95,
            ),
            ActiveViewCandidate(
                name="side_oblique_stereo",
                cam_pos_world=np.array([min(-0.06, ax - 0.050), np.clip(ay + 0.070, -0.18, 0.24), cam_z + 0.01], dtype=np.float64),
                look_target_world=look_pt,
                expected_info_gain=0.93,
            ),
            ActiveViewCandidate(
                name="high_center_overview",
                cam_pos_world=np.array([min(-0.09, ax - 0.075), np.clip(ay, -0.20, 0.20), cam_z + 0.04], dtype=np.float64),
                look_target_world=look_pt,
                expected_info_gain=0.80,
            ),
        ]
        return candidates

    @staticmethod
    def cam_pose_to_eef_target(desired_cam_pos: np.ndarray, look_target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert desired wrist-camera optical center & look-at target into Panda EEF `(pos, rot_mat)`."""
        r_eef = build_lookat_wrist_orientation(desired_cam_pos, look_target)
        eef_pos = desired_cam_pos - r_eef @ HAND_EYE_OFFSET_LOCAL
        return eef_pos, r_eef

    def execute_active_reobservation(
        self,
        env,
        monitor: VisualStateMonitor,
        initial_obs: Dict,
        anchor_pos: Optional[np.ndarray] = None,
        max_views: int = 2,
        step_hook: StepHook = None,
    ) -> Tuple[PerceivedState, Dict, int]:
        """
        Actively move wrist camera through stereo viewpoints, fuse multi-view RGB-D point clouds,
        and return `(fused_perceived_state, latest_obs, steps_used)`.
        """
        table_z = float(getattr(env, "table_offset", [0, 0, 0.80])[2])
        start_step = int(getattr(env, "timestep", 0))

        red_clouds: List[np.ndarray] = []
        gold_clouds: List[np.ndarray] = []

        # Include initial wrist camera view if available before moving
        if "robot0_eye_in_hand_image" in initial_obs and initial_obs.get("robot0_eye_in_hand_depth") is not None:
            c0 = monitor.extract_rgbd_pointclouds(
                env,
                initial_obs["robot0_eye_in_hand_image"],
                initial_obs["robot0_eye_in_hand_depth"],
                "robot0_eye_in_hand",
            )
            if len(c0["red"]) > 0:
                red_clouds.append(c0["red"])
            if len(c0["gold"]) > 0:
                gold_clouds.append(c0["gold"])

        views = self.generate_exploration_views(anchor_pos=anchor_pos, table_z=table_z)
        latest_obs = initial_obs

        for view in views[:max_views]:
            if getattr(env, "done", False):
                break
            eef_pos, eef_rot = self.cam_pose_to_eef_target(view.cam_pos_world, view.look_target_world)
            latest_obs, _ = move_eef_to_pose(
                env,
                target_pos=eef_pos,
                target_rot=eef_rot,
                gripper_cmd=-1.0,
                max_steps=20,
                pos_tol=0.007,
                ori_tol_rad=0.06,
                min_z_floor=table_z + 0.175,
                step_hook=step_hook,
            )
            # Settle 2 control steps for crisp, stationary RGB-D capture
            latest_obs, _ = move_eef_to_pose(
                env,
                target_pos=eef_pos,
                target_rot=eef_rot,
                gripper_cmd=-1.0,
                max_steps=2,
                fixed_steps=True,
                min_z_floor=table_z + 0.175,
                step_hook=step_hook,
            )

            if "robot0_eye_in_hand_image" in latest_obs and latest_obs.get("robot0_eye_in_hand_depth") is not None:
                cv_pts = monitor.extract_rgbd_pointclouds(
                    env,
                    latest_obs["robot0_eye_in_hand_image"],
                    latest_obs["robot0_eye_in_hand_depth"],
                    "robot0_eye_in_hand",
                )
                if len(cv_pts["red"]) > 0:
                    red_clouds.append(cv_pts["red"])
                if len(cv_pts["gold"]) > 0:
                    gold_clouds.append(cv_pts["gold"])

            # If target wasn't found near pickup prior (e.g. rolled near center/coaster), expand to overview
            total_pts = sum(len(x) for x in red_clouds) + sum(len(x) for x in gold_clouds)
            if total_pts >= 250 and len(red_clouds) >= 1 and len(gold_clouds) >= 1 and view.name == "side_oblique_stereo":
                break

        # Fallback broader sweep toward table center if object rolled outside pickup zone
        if sum(len(x) for x in red_clouds) + sum(len(x) for x in gold_clouds) < 30 and not getattr(env, "done", False):
            broad_cam = np.array([-0.14, 0.01, table_z + 0.30], dtype=np.float64)
            broad_look = np.array([0.00, 0.01, table_z + 0.03], dtype=np.float64)
            eef_pos, eef_rot = self.cam_pose_to_eef_target(broad_cam, broad_look)
            latest_obs, _ = move_eef_to_pose(
                env,
                target_pos=eef_pos,
                target_rot=eef_rot,
                gripper_cmd=-1.0,
                max_steps=20,
                min_z_floor=table_z + 0.14,
                step_hook=step_hook,
            )
            if "robot0_eye_in_hand_image" in latest_obs and latest_obs.get("robot0_eye_in_hand_depth") is not None:
                cv_pts = monitor.extract_rgbd_pointclouds(
                    env,
                    latest_obs["robot0_eye_in_hand_image"],
                    latest_obs["robot0_eye_in_hand_depth"],
                    "robot0_eye_in_hand",
                )
                red_clouds.append(cv_pts["red"])
                gold_clouds.append(cv_pts["gold"])

        # Return wrist to neutral elevated home posture so subsequent pre-grasp starts from clean canonical pose
        if not getattr(env, "done", False):
            from controllers.skill_primitives import R_CANONICAL_DOWN

            neutral_home = np.array([-0.08, -0.02, table_z + 0.22], dtype=np.float64)
            latest_obs, _ = move_eef_to_pose(
                env,
                target_pos=neutral_home,
                target_rot=R_CANONICAL_DOWN,
                gripper_cmd=-1.0,
                max_steps=16,
                pos_tol=0.015,
                ori_tol_rad=0.08,
                min_z_floor=table_z + 0.16,
                step_hook=step_hook,
            )

        fused_state = monitor.observe(
            env,
            latest_obs,
            use_wrist_cam=False,
            extra_red_clouds=red_clouds,
            extra_gold_clouds=gold_clouds,
        )
        # Preserve occlusion flag from initial observation if agentview was blocked
        init_ag_masks = monitor.segment_hsv_masks(initial_obs["agentview_image"])
        init_ag_px = int(np.count_nonzero(init_ag_masks["red"]) + np.count_nonzero(init_ag_masks["gold"]))
        if init_ag_px < monitor.min_visible_pixels:
            fused_state.agentview_occluded = True
        steps_used = int(getattr(env, "timestep", 0)) - start_step
        return fused_state, latest_obs, steps_used
