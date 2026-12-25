"""
Visual State Monitor for ActiveSimLoop (`perception/state_monitor.py`).

Performs 100% sensor-driven perception from rendered RGB-D cameras (`agentview` &
`robot0_eye_in_hand`) + robot joint/gripper proprioception (ZERO access to privileged
MuJoCo object ground-truth `body_xpos` / `body_xmat`):
    1. Occlusion detection on 3rd-person `agentview` via HSV target pixel visibility &
       dark-slate occluder barrier detection.
    2. 6D object pose & scale estimation (`center_xyz`, `axis_unit_vec`, `tilt_deg`,
       `azimuth_rad`, `size_scale`) via multi-view RGB-D point cloud fusion + RANSAC
       top-cap plane normal estimation (for upright/tilted states) and PCA major-axis
       estimation (for toppled ~90-deg states).
    3. Proprioceptive grasp-slip detection via parallel-jaw finger opening width.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from robosuite.utils.camera_utils import (
    get_camera_extrinsic_matrix,
    get_camera_intrinsic_matrix,
    get_real_depth_map,
)


NOMINAL_PILLAR_HALF_SIZE = np.array([0.0185, 0.0185, 0.0520], dtype=np.float64)
DEFAULT_PICKUP_PRIOR = np.array([-0.020, -0.085, 0.852], dtype=np.float64)
DEFAULT_COASTER_POS = np.array([-0.020, +0.125, 0.803], dtype=np.float64)


@dataclass
class PerceivedState:
    """Structured perception output consumed by System 2 VLM & Closed-Loop Agent."""

    visible_in_agentview: bool
    visible_in_wrist: bool
    agentview_occluded: bool
    agentview_red_px: int
    agentview_gold_px: int
    wrist_red_px: int
    wrist_gold_px: int
    pose_confident: bool

    est_pillar_pos: np.ndarray
    est_pillar_axis: np.ndarray
    est_tilt_deg: float
    est_azimuth_rad: float
    est_size_scale: float
    est_half_size: np.ndarray
    est_coaster_pos: np.ndarray

    gripper_width_m: float
    grasp_holding_object: bool
    tilt_anomaly: bool
    on_target_coaster: bool
    task_visually_complete: bool
    num_fused_points: int = 0


class VisualStateMonitor:
    """Sensor-only occlusion, tilt anomaly, and 3D pose estimator."""

    def __init__(
        self,
        min_visible_pixels: int = 35,
        tilt_anomaly_thresh_deg: float = 10.0,
        coaster_xy_tol_m: float = 0.041,
        seed: int = 42,
    ):
        self.min_visible_pixels = min_visible_pixels
        self.tilt_anomaly_thresh_deg = tilt_anomaly_thresh_deg
        self.coaster_xy_tol_m = coaster_xy_tol_m
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def segment_hsv_masks(rgb_img: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract boolean masks for Crimson-Red pillar body, Bright-Gold top cap, and Emerald coaster."""
        hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
        # Crimson-Red [0.88, 0.16, 0.18] has hue ~0..4 / 173..180 (strictly disjoint from orange header hue ~10..15)
        r1 = cv2.inRange(hsv, np.array([0, 115, 65]), np.array([7, 255, 255]))
        r2 = cv2.inRange(hsv, np.array([170, 115, 65]), np.array([180, 255, 255]))
        red_mask = (r1 | r2) > 0

        gold_mask = cv2.inRange(hsv, np.array([18, 120, 100]), np.array([35, 255, 255])) > 0
        coaster_mask = cv2.inRange(hsv, np.array([62, 90, 80]), np.array([88, 255, 255])) > 0
        occluder_header_mask = cv2.inRange(hsv, np.array([9, 120, 90]), np.array([16, 255, 245])) > 0

        return {
            "red": red_mask,
            "gold": gold_mask,
            "coaster": coaster_mask,
            "occluder_header": occluder_header_mask,
        }

    def extract_rgbd_pointclouds(
        self,
        env,
        rgb_img: np.ndarray,
        raw_depth: Optional[np.ndarray],
        cam_name: str,
        min_world_z: float = 0.801,
        max_world_z: float = 1.35,
    ) -> Dict[str, np.ndarray]:
        """Back-project segmented target pixels into 3D MuJoCo world coordinates."""
        masks = self.segment_hsv_masks(rgb_img)
        if raw_depth is None:
            return {k: np.empty((0, 3), dtype=np.float64) for k in ("red", "gold", "coaster")}

        h, w, _ = rgb_img.shape
        real_depth = get_real_depth_map(env.sim, raw_depth)
        if real_depth.ndim == 3:
            real_depth = real_depth[:, :, 0]

        K = get_camera_intrinsic_matrix(env.sim, cam_name, h, w)
        T_cam2world = get_camera_extrinsic_matrix(env.sim, cam_name)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        clouds: Dict[str, np.ndarray] = {}
        for key in ("red", "gold", "coaster"):
            vs, us = np.nonzero(masks[key])
            if len(us) == 0:
                clouds[key] = np.empty((0, 3), dtype=np.float64)
                continue
            zs = real_depth[vs, us].astype(np.float64)
            valid = (zs > 0.04) & (zs < 2.2)
            us_v, vs_v, zs_v = us[valid], vs[valid], zs[valid]
            if len(zs_v) == 0:
                clouds[key] = np.empty((0, 3), dtype=np.float64)
                continue

            xs = (us_v - cx) * zs_v / fx
            ys = (vs_v - cy) * zs_v / fy
            pts_cam = np.stack([xs, ys, zs_v, np.ones_like(zs_v)], axis=1)
            pts_world = (T_cam2world @ pts_cam.T).T[:, :3]

            z_lo = 0.795 if key == "coaster" else min_world_z
            keep = (
                (pts_world[:, 2] >= z_lo)
                & (pts_world[:, 2] <= max_world_z)
                & (np.abs(pts_world[:, 0]) < 0.38)
                & (np.abs(pts_world[:, 1]) < 0.38)
            )
            clouds[key] = pts_world[keep]
        return clouds

    def estimate_pose_from_clouds(
        self,
        P_red: np.ndarray,
        P_gold: np.ndarray,
        table_z: float = 0.80,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float, bool]:
        """
        Estimate `(center_xyz, axis_world, tilt_deg, azimuth_rad, size_scale, confident)`
        from fused 3D surface point clouds of Red lower body & Gold upper cap.
        """
        n_red, n_gold = len(P_red), len(P_gold)
        if n_red + n_gold < 20:
            return (
                DEFAULT_PICKUP_PRIOR.copy(),
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
                0.0,
                0.0,
                1.0,
                False,
            )

        P_all = np.concatenate([p for p in (P_red, P_gold) if len(p) > 0], axis=0)

        # Require sufficient gold points (~0.2% of frame area, >=120 at 256x256) so an FOV-edge clip isn't confident
        if n_gold >= 20 and n_red < 10:
            axis = self._ransac_plane_normal(P_gold, dir_hint=np.array([0.0, 0.0, 1.0]), min_cos_hint=0.72)
            top_center, w_est = self._plane_patch_center_and_halfwidth(P_gold, axis)
            est_scale = float(np.clip(w_est / NOMINAL_PILLAR_HALF_SIZE[0], 0.75, 1.25))
            est_half_h = float(NOMINAL_PILLAR_HALF_SIZE[2] * est_scale)
            est_center = top_center - est_half_h * axis
            tilt_deg = float(np.rad2deg(np.arccos(np.clip(axis[2], -1.0, 1.0))))
            az_rad = float(np.arctan2(axis[1], axis[0])) if tilt_deg > 2.0 else 0.0
            is_conf = bool(n_gold >= int(120 * getattr(self, "_last_area_scale", 1.0)))
            return est_center, axis, tilt_deg, az_rad, est_scale, is_conf

        # Case 2: Only Red body visible (partial view)
        if n_red >= 20 and n_gold < 8:
            est_center = np.median(P_red, axis=0)
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            return est_center, axis, 0.0, 0.0, 1.0, False

        # Case 3: Both Red body and Gold top cap visible
        dir_hint = np.median(P_gold, axis=0) - np.median(P_red, axis=0)
        hint_norm = float(np.linalg.norm(dir_hint))
        dir_hint = dir_hint / (hint_norm + 1e-9)

        # Subcase 3a: Toppled nearly flat on table (dir_hint[2] <= 0.35 -> tilt ~ 70..110 deg)
        if dir_hint[2] <= 0.35:
            mean_all = P_all.mean(axis=0)
            _, _, vt = np.linalg.svd(P_all - mean_all, full_matrices=False)
            axis = vt[0]
            if np.dot(axis, dir_hint) < 0:
                axis = -axis
            proj_z = P_all @ axis
            z_lo, z_hi = float(np.percentile(proj_z, 1.5)), float(np.percentile(proj_z, 98.5))
            est_half_h = 0.5 * (z_hi - z_lo)
            est_scale = float(np.clip(est_half_h / NOMINAL_PILLAR_HALF_SIZE[2], 0.75, 1.25))
            est_w = float(NOMINAL_PILLAR_HALF_SIZE[0] * est_scale)

            horiz_axis = np.array([-axis[1], axis[0], 0.0], dtype=np.float64)
            h_norm = float(np.linalg.norm(horiz_axis))
            horiz_axis = horiz_axis / h_norm if h_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
            proj_h = P_all @ horiz_axis
            ch = 0.5 * (float(np.percentile(proj_h, 3.0)) + float(np.percentile(proj_h, 97.0)))
            cz = 0.5 * (z_lo + z_hi)
            xy_center = ch * horiz_axis[:2] + cz * axis[:2]
            top_z = float(np.percentile(P_all[:, 2], 96.0))
            est_center = np.array([xy_center[0], xy_center[1], max(table_z + est_w, top_z - est_w)], dtype=np.float64)
            tilt_deg = float(np.rad2deg(np.arccos(np.clip(axis[2], -1.0, 1.0))))
            az_rad = float(np.arctan2(axis[1], axis[0]))
            return est_center, axis, tilt_deg, az_rad, est_scale, True

        # Subcase 3b: Upright or leaning (0..70 deg) -> isolate upper cap end along dir_hint
        # so vertical side-faces of the 3D Gold cap box cannot form a false diagonal RANSAC plane
        proj_gold_hint = P_gold @ dir_hint
        top_cut = float(np.percentile(proj_gold_hint, 52.0))
        P_gold_top = P_gold[proj_gold_hint >= top_cut]
        if len(P_gold_top) < 16:
            P_gold_top = P_gold
        axis = self._ransac_plane_normal(P_gold_top, dir_hint=dir_hint, min_cos_hint=0.90)
        top_center, w_est = self._plane_patch_center_and_halfwidth(P_gold, axis)
        proj_all = P_all @ axis
        axial_span = float(np.percentile(proj_all, 99.5) - np.percentile(proj_all, 0.5))
        scale_span = axial_span / (2.0 * NOMINAL_PILLAR_HALF_SIZE[2])
        scale_width = w_est / NOMINAL_PILLAR_HALF_SIZE[0]
        est_scale = float(np.clip(0.55 * scale_span + 0.45 * scale_width, 0.75, 1.25))
        est_half_h = float(NOMINAL_PILLAR_HALF_SIZE[2] * est_scale)

        est_center = top_center - est_half_h * axis
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(axis[2], -1.0, 1.0))))
        az_rad = float(np.arctan2(axis[1], axis[0])) if tilt_deg > 2.0 else 0.0
        return est_center, axis, tilt_deg, az_rad, est_scale, True

    def _ransac_plane_normal(
        self,
        pts: np.ndarray,
        dir_hint: np.ndarray,
        min_cos_hint: float = 0.85,
    ) -> np.ndarray:
        n_pts = len(pts)
        if n_pts < 12:
            return dir_hint.copy()

        best_inliers = None
        best_count = -1
        trials = min(140, max(45, n_pts // 4))

        for _ in range(trials):
            idx = self.rng.choice(n_pts, size=3, replace=False)
            p0, p1, p2 = pts[idx]
            n = np.cross(p1 - p0, p2 - p0)
            norm_n = float(np.linalg.norm(n))
            if norm_n < 1e-8:
                continue
            n /= norm_n
            if np.dot(n, dir_hint) < 0:
                n = -n
            if float(np.dot(n, dir_hint)) < min_cos_hint:
                continue
            inliers = np.abs((pts - p0) @ n) < 0.0015
            cnt = int(np.count_nonzero(inliers))
            if cnt > best_count:
                best_count = cnt
                best_inliers = inliers

        if best_inliers is not None and best_count >= 10:
            inlier_pts = pts[best_inliers]
            _, _, vt = np.linalg.svd(inlier_pts - inlier_pts.mean(axis=0), full_matrices=False)
            normal = vt[2]
            if np.dot(normal, dir_hint) < 0:
                normal = -normal
            normal = normal / (np.linalg.norm(normal) + 1e-9)
            if float(np.dot(normal, dir_hint)) >= min_cos_hint - 0.04:
                return normal

        return dir_hint.copy()

    def _plane_patch_center_and_halfwidth(self, pts_gold: np.ndarray, axis: np.ndarray) -> Tuple[np.ndarray, float]:
        # Select top-face points near maximum projection along `axis`
        proj_a = pts_gold @ axis
        top_z = float(np.percentile(proj_a, 96.0))
        top_mask = np.abs(proj_a - top_z) < 0.0035
        pts_top = pts_gold[top_mask] if np.count_nonzero(top_mask) >= 8 else pts_gold

        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u1 = np.cross(axis, ref)
        u1 /= np.linalg.norm(u1) + 1e-9
        u2 = np.cross(axis, u1)
        u2 /= np.linalg.norm(u2) + 1e-9

        t1 = pts_top @ u1
        t2 = pts_top @ u2
        tz = float(np.median(pts_top @ axis))
        lo1, hi1 = float(np.percentile(t1, 2.5)), float(np.percentile(t1, 97.5))
        lo2, hi2 = float(np.percentile(t2, 2.5)), float(np.percentile(t2, 97.5))

        c1 = 0.5 * (lo1 + hi1)
        c2 = 0.5 * (lo2 + hi2)
        w_est = 0.25 * ((hi1 - lo1) + (hi2 - lo2))
        top_center = c1 * u1 + c2 * u2 + tz * axis
        return top_center, float(w_est)

    def observe(
        self,
        env,
        obs: Dict,
        use_wrist_cam: bool = True,
        extra_red_clouds: Optional[List[np.ndarray]] = None,
        extra_gold_clouds: Optional[List[np.ndarray]] = None,
        min_world_z: float = 0.801,
    ) -> PerceivedState:
        """Run complete visual & proprioceptive state estimation from current sensor observations."""
        ag_rgb = obs["agentview_image"]
        ag_depth = obs.get("agentview_depth", None)
        area_scale = float(ag_rgb.shape[0] * ag_rgb.shape[1]) / (256.0 * 256.0)
        self._last_area_scale = max(1.0, area_scale)
        min_vis_px = max(20, int(round(self.min_visible_pixels * area_scale)))

        ag_masks = self.segment_hsv_masks(ag_rgb)
        ag_red_px = int(np.count_nonzero(ag_masks["red"]))
        ag_gold_px = int(np.count_nonzero(ag_masks["gold"]))
        ag_vis = (ag_red_px + ag_gold_px) >= min_vis_px

        wr_red_px, wr_gold_px, wr_vis = 0, 0, False
        if use_wrist_cam and "robot0_eye_in_hand_image" in obs:
            wr_rgb = obs["robot0_eye_in_hand_image"]
            wr_scale = float(wr_rgb.shape[0] * wr_rgb.shape[1]) / (256.0 * 256.0)
            self._last_area_scale = max(1.0, wr_scale)
            wr_masks = self.segment_hsv_masks(wr_rgb)
            wr_red_px = int(np.count_nonzero(wr_masks["red"]))
            wr_gold_px = int(np.count_nonzero(wr_masks["gold"]))
            wr_vis = (wr_red_px + wr_gold_px) >= max(20, int(round(self.min_visible_pixels * wr_scale)))

        # Occlusion detected if agentview fails to see the target (or sees the occluder barrier header)
        occluder_header_px = int(np.count_nonzero(ag_masks["occluder_header"]))
        agentview_occluded = (not ag_vis) or (
            occluder_header_px > int(150 * area_scale) and (ag_red_px + ag_gold_px) < int(120 * area_scale)
        )

        red_list: List[np.ndarray] = []
        gold_list: List[np.ndarray] = []
        coaster_list: List[np.ndarray] = []

        if ag_vis and ag_depth is not None:
            c_ag = self.extract_rgbd_pointclouds(env, ag_rgb, ag_depth, "agentview", min_world_z=min_world_z)
            red_list.append(c_ag["red"])
            gold_list.append(c_ag["gold"])
            coaster_list.append(c_ag["coaster"])
        elif ag_depth is not None:
            c_ag = self.extract_rgbd_pointclouds(env, ag_rgb, ag_depth, "agentview", min_world_z=min_world_z)
            coaster_list.append(c_ag["coaster"])

        if use_wrist_cam and wr_vis and obs.get("robot0_eye_in_hand_depth", None) is not None:
            c_wr = self.extract_rgbd_pointclouds(
                env,
                obs["robot0_eye_in_hand_image"],
                obs["robot0_eye_in_hand_depth"],
                "robot0_eye_in_hand",
                min_world_z=min_world_z,
            )
            red_list.append(c_wr["red"])
            gold_list.append(c_wr["gold"])
            coaster_list.append(c_wr["coaster"])

        if extra_red_clouds:
            red_list.extend(extra_red_clouds)
        if extra_gold_clouds:
            gold_list.extend(extra_gold_clouds)

        P_red = np.concatenate(red_list, axis=0) if red_list else np.empty((0, 3), dtype=np.float64)
        P_gold = np.concatenate(gold_list, axis=0) if gold_list else np.empty((0, 3), dtype=np.float64)
        P_coaster = np.concatenate(coaster_list, axis=0) if coaster_list else np.empty((0, 3), dtype=np.float64)

        if len(P_coaster) >= 30:
            c_xy = 0.5 * (np.percentile(P_coaster[:, :2], 5, axis=0) + np.percentile(P_coaster[:, :2], 95, axis=0))
            c_z = float(np.percentile(P_coaster[:, 2], 90))
            est_coaster_pos = np.array([c_xy[0], c_xy[1], c_z], dtype=np.float64)
        else:
            est_coaster_pos = DEFAULT_COASTER_POS.copy()

        table_z = float(getattr(env, "table_offset", [0, 0, 0.80])[2])
        est_pos, est_axis, est_tilt, est_az, est_scale, confident = self.estimate_pose_from_clouds(
            P_red=P_red,
            P_gold=P_gold,
            table_z=table_z,
        )
        est_half_size = NOMINAL_PILLAR_HALF_SIZE * est_scale

        # Proprioceptive finger jaw width (meters)
        gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
        gripper_width = float(abs(gq[0] - gq[1]))
        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        dist_eef_obj = float(np.linalg.norm(eef_pos - est_pos)) if confident else 1.0
        # Holding object if jaws are closed onto a solid width (1.5 cm .. 6.2 cm) and object is near EEF
        holding = (0.014 <= gripper_width <= 0.062) and (dist_eef_obj < 0.11)

        xy_to_coaster = float(np.linalg.norm(est_pos[:2] - est_coaster_pos[:2]))
        bottom_pos = est_pos - est_half_size[2] * est_axis
        on_coaster = confident and (xy_to_coaster < self.coaster_xy_tol_m) and (abs(bottom_pos[2] - est_coaster_pos[2]) < 0.018)
        tilt_anomaly = est_tilt >= self.tilt_anomaly_thresh_deg
        visually_done = bool(on_coaster and (not tilt_anomaly) and (not holding) and gripper_width > 0.045)

        return PerceivedState(
            visible_in_agentview=ag_vis,
            visible_in_wrist=wr_vis,
            agentview_occluded=agentview_occluded,
            agentview_red_px=ag_red_px,
            agentview_gold_px=ag_gold_px,
            wrist_red_px=wr_red_px,
            wrist_gold_px=wr_gold_px,
            pose_confident=confident,
            est_pillar_pos=est_pos,
            est_pillar_axis=est_axis,
            est_tilt_deg=round(est_tilt, 2),
            est_azimuth_rad=round(est_az, 4),
            est_size_scale=round(est_scale, 4),
            est_half_size=est_half_size,
            est_coaster_pos=est_coaster_pos,
            gripper_width_m=round(gripper_width, 5),
            grasp_holding_object=holding,
            tilt_anomaly=tilt_anomaly,
            on_target_coaster=on_coaster,
            task_visually_complete=visually_done,
            num_fused_points=int(len(P_red) + len(P_gold)),
        )
