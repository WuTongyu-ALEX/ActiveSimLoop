"""
Custom robosuite long-horizon manipulation environment: TiltRecoverPlaceEnv.

Task:
    Grasp a dual-colored rectangular pillar (crimson body + gold top cap),
    recover/upright it if tilted or externally perturbed, and place it standing
    upright (gold cap up) inside the emerald target coaster.

Supported Test Suites (one-click switchable via `env.set_suite(...)`):
    1. ID-Clean     : Upright pillar (0 deg), no occlusion, nominal size & friction, no impulse.
    2. OOD-Tilt     : Initial stable tilt (18~42 deg leaning on support cylinder) + lateral
                      micro-impulse perturbation upon lifting.
    3. OOD-Occluded : 3rd-person `agentview` blocked by physical occluder screen + initial tilt
                      (15~38 deg) + OOD pillar size scale (+/-20%) & friction scale (0.7~1.3x)
                      + lateral micro-impulse.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import robosuite.macros as macros
from robosuite.environments.base import REGISTERED_ENVS
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import CompositeObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string, new_body, new_geom, new_site
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.transform_utils import convert_quat

from envs.win_platform import setup_windows_runtime

setup_windows_runtime()
macros.IMAGE_CONVENTION = "opencv"


SUITE_PRESETS: Dict[str, Dict] = {
    "ID-Clean": {
        "tilt_deg_range": (0.0, 0.0),
        "lateral_impulse": 0.0,
        "occluder_enabled": False,
        "size_scale_range": (1.0, 1.0),
        "friction_scale_range": (1.0, 1.0),
    },
    "OOD-Tilt": {
        "tilt_deg_range": (24.0, 45.0),
        "lateral_impulse": 0.24,  # Calibrated micro-impulse (N) on ~64g block inducing in-hand tilt/slip
        "occluder_enabled": False,
        "size_scale_range": (1.0, 1.0),
        "friction_scale_range": (0.90, 1.10),
    },
    "OOD-Occluded": {
        "tilt_deg_range": (22.0, 42.0),
        "lateral_impulse": 0.18,
        "occluder_enabled": True,
        "size_scale_range": (0.80, 1.20),
        "friction_scale_range": (0.70, 1.30),
    },
}


def make_panda_osc_controller_config(input_ref_frame: str = "world") -> Dict:
    """Clean single-arm Franka Panda OSC_POSE composite controller config (robosuite 1.5+)."""
    return {
        "type": "BASIC",
        "body_parts": {
            "right": {
                "type": "OSC_POSE",
                "input_max": 1,
                "input_min": -1,
                "output_max": [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
                "output_min": [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
                "kp": 150,
                "damping_ratio": 1,
                "impedance_mode": "fixed",
                "kp_limits": [0, 300],
                "damping_ratio_limits": [0, 10],
                "position_limits": None,
                "orientation_limits": None,
                "uncouple_pos_ori": True,
                "input_type": "delta",
                "input_ref_frame": input_ref_frame,
                "interpolation": None,
                "ramp_ratio": 0.2,
                "gripper": {"type": "GRIP"},
            }
        },
    }


def axis_angle_to_quat_wxyz(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Convert unit axis + angle (rad) to MuJoCo (w, x, y, z) quaternion."""
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-9 or abs(angle_rad) < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = axis / axis_norm
    half = 0.5 * angle_rad
    s = np.sin(half)
    return np.array([np.cos(half), u[0] * s, u[1] * s, u[2] * s], dtype=np.float64)


class TiltRecoverPlaceEnv(ManipulationEnv):
    """
    Long-horizon grasp-upright-place manipulation benchmark with switchable OOD perturbations.
    """

    NOMINAL_HALF_SIZE = np.array([0.0185, 0.0185, 0.0520], dtype=np.float64)  # 3.7 x 3.7 x 10.4 cm
    NOMINAL_FRICTION = np.array([1.15, 0.010, 0.0005], dtype=np.float64)
    PROP_RADIUS = 0.0180  # 1.8 cm radius horizontal support cylinder
    PROP_HALF_LEN = 0.055
    PICKUP_CENTER_XY = np.array([-0.020, -0.085], dtype=np.float64)
    TARGET_CENTER_XY = np.array([-0.020, +0.125], dtype=np.float64)
    COASTER_RADIUS = 0.048
    COASTER_HALF_THICK = 0.0015
    PARKED_POS = np.array([0.0, 0.0, 0.15], dtype=np.float64)

    def __init__(
        self,
        robots="Panda",
        suite_name: str = "ID-Clean",
        controller_configs: Optional[Dict] = None,
        gripper_types="default",
        initialization_noise="default",
        table_full_size=(0.8, 0.8, 0.05),
        table_friction=(1.0, 5e-3, 1e-4),
        use_camera_obs: bool = True,
        use_object_obs: bool = True,
        reward_scale: float = 1.0,
        reward_shaping: bool = True,
        has_renderer: bool = False,
        has_offscreen_renderer: bool = True,
        render_camera: str = "agentview",
        render_collision_mesh: bool = False,
        render_visual_mesh: bool = True,
        render_gpu_device_id: int = -1,
        control_freq: int = 20,
        lite_physics: bool = True,
        horizon: int = 250,
        ignore_done: bool = False,
        hard_reset: bool = False,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights: int = 256,
        camera_widths: int = 256,
        camera_depths: bool = False,
        camera_segmentations=None,
        seed: Optional[int] = 42,
        suite_overrides: Optional[Dict] = None,
    ):
        if suite_name not in SUITE_PRESETS:
            raise ValueError(f"Unknown suite_name '{suite_name}'. Must be one of {list(SUITE_PRESETS.keys())}")

        self.suite_name = suite_name
        self.suite_overrides = copy.deepcopy(suite_overrides) if suite_overrides else {}
        self.table_full_size = table_full_size
        self.table_friction = table_friction
        self.table_offset = np.array((0.0, 0.0, 0.80), dtype=np.float64)
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping
        self.use_object_obs = use_object_obs

        if controller_configs is None:
            controller_configs = make_panda_osc_controller_config(input_ref_frame="world")

        # Runtime episode physical parameters (populated on every reset)
        self.episode_params: Dict = {
            "suite_name": self.suite_name,
            "initial_tilt_deg": 0.0,
            "tilt_azimuth_rad": 0.0,
            "size_scale": 1.0,
            "friction_scale": 1.0,
            "occluder_enabled": False,
            "lateral_impulse": 0.0,
        }
        self._nominal_geom_records = []
        self._nominal_pillar_mass = None
        self._nominal_pillar_inertia = None

        # Runtime disturbance state
        self.impulse_triggered = False
        self._pending_impulse_steps = 0
        self._pending_impulse_force = np.zeros(3, dtype=np.float64)

        super().__init__(
            robots=robots,
            env_configuration="default",
            controller_configs=controller_configs,
            base_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            lite_physics=lite_physics,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=list(camera_names) if isinstance(camera_names, (list, tuple)) else camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer="mjviewer",
            renderer_config=None,
            seed=seed,
        )

    def get_active_suite_config(self) -> Dict:
        cfg = copy.deepcopy(SUITE_PRESETS[self.suite_name])
        if self.suite_name in self.suite_overrides:
            cfg.update(self.suite_overrides[self.suite_name])
        return cfg

    def set_suite(self, suite_name: str, reset: bool = True, seed: Optional[int] = None):
        """One-click switch between ID-Clean, OOD-Tilt, and OOD-Occluded without recompiling XML."""
        if suite_name not in SUITE_PRESETS:
            raise ValueError(f"Unknown suite_name '{suite_name}'. Valid: {list(SUITE_PRESETS.keys())}")
        self.suite_name = suite_name
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if reset:
            return self.reset()
        return None

    def _load_model(self):
        super()._load_model()

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        # 1. Target placement coaster (Emerald green pad + center white bullseye)
        coaster_z = self.table_offset[2] + self.COASTER_HALF_THICK
        coaster_body = new_body(
            name="target_coaster",
            pos=[self.TARGET_CENTER_XY[0], self.TARGET_CENTER_XY[1], coaster_z],
        )
        coaster_body.append(
            new_geom(
                name="coaster_pad_col",
                type="cylinder",
                size=[self.COASTER_RADIUS, self.COASTER_HALF_THICK],
                rgba=[0.12, 0.75, 0.42, 1.0],
                friction=[1.3, 0.02, 0.001],
                group=0,
            )
        )
        coaster_body.append(
            new_geom(
                name="coaster_pad_vis",
                type="cylinder",
                size=[self.COASTER_RADIUS, self.COASTER_HALF_THICK],
                rgba=[0.12, 0.75, 0.42, 1.0],
                contype=0,
                conaffinity=0,
                group=1,
            )
        )
        coaster_body.append(
            new_geom(
                name="coaster_bullseye_vis",
                type="cylinder",
                pos=[0.0, 0.0, 0.0004],
                size=[0.013, self.COASTER_HALF_THICK],
                rgba=[0.95, 0.98, 0.95, 1.0],
                contype=0,
                conaffinity=0,
                group=1,
            )
        )
        coaster_body.append(
            new_site(
                name="target_site",
                pos=[0.0, 0.0, self.COASTER_HALF_THICK],
                size=[0.005, 0.005, 0.005],
                rgba=[0.1, 0.9, 0.3, 0.0],
            )
        )
        mujoco_arena.worldbody.append(coaster_body)

        # 2. Cylindrical tilt prop bar (repositioned dynamically per episode; parked under table in ID-Clean)
        prop_body = new_body(name="tilt_prop", pos=self.PARKED_POS.tolist())
        # Default cylinder axis in MuJoCo is local Z; rotate 90 deg about X so cylinder lies along local Y
        prop_quat_horizontal = [0.70710678, 0.70710678, 0.0, 0.0]
        prop_body.append(
            new_geom(
                name="tilt_prop_col",
                type="cylinder",
                size=[self.PROP_RADIUS, self.PROP_HALF_LEN],
                quat=prop_quat_horizontal,
                rgba=[0.48, 0.38, 0.28, 1.0],
                friction=[1.2, 0.02, 0.001],
                group=0,
            )
        )
        prop_body.append(
            new_geom(
                name="tilt_prop_vis",
                type="cylinder",
                size=[self.PROP_RADIUS, self.PROP_HALF_LEN],
                quat=prop_quat_horizontal,
                rgba=[0.48, 0.38, 0.28, 1.0],
                contype=0,
                conaffinity=0,
                group=1,
            )
        )
        mujoco_arena.worldbody.append(prop_body)

        # 3. Physical Occluder Screen (blocks 3rd-person `agentview` in OOD-Occluded; parked under table otherwise)
        occ_body = new_body(name="occluder_panel", pos=self.PARKED_POS.tolist())
        # Visual + non-interfering collision screen at x=+0.17 (away from robot arm workspace)
        occ_body.append(
            new_geom(
                name="occluder_board_vis",
                type="box",
                size=[0.007, 0.092, 0.165],
                rgba=[0.20, 0.24, 0.30, 1.0],
                contype=0,
                conaffinity=0,
                group=1,
            )
        )
        # Subtle warning stripe at top edge of occluder so human viewers immediately recognize the barrier
        occ_body.append(
            new_geom(
                name="occluder_header_vis",
                type="box",
                pos=[0.0, 0.0, 0.157],
                size=[0.008, 0.093, 0.009],
                rgba=[0.85, 0.42, 0.12, 1.0],
                contype=0,
                conaffinity=0,
                group=1,
            )
        )
        mujoco_arena.worldbody.append(occ_body)

        # 4. Target Object: Dual-colored rectangular pillar (lower 75% Crimson Red, upper 25% Bright Gold)
        w, _, h = self.NOMINAL_HALF_SIZE
        lower_hz = 0.75 * h
        upper_hz = 0.25 * h
        lower_z = -0.25 * h
        upper_z = +0.75 * h

        self.pillar = CompositeObject(
            name="pillar",
            total_size=[w, w, h],
            geom_types=["box", "box"],
            geom_sizes=[[w, w, lower_hz], [w, w, upper_hz]],
            geom_locations=[[0.0, 0.0, lower_z], [0.0, 0.0, upper_z]],
            geom_names=["body_red", "cap_gold"],
            geom_rgbas=[[0.88, 0.16, 0.18, 1.0], [0.98, 0.80, 0.10, 1.0]],
            geom_frictions=[self.NOMINAL_FRICTION.tolist(), self.NOMINAL_FRICTION.tolist()],
            locations_relative_to_center=True,
            density=450.0,  # ~68g realistic graspable plastic/wood block
            solref=[0.012, 1.1],
            solimp=[0.92, 0.98, 0.001],
        )

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.pillar,
        )
        # Ensure MJCF offscreen framebuffer supports high-resolution HD video recording (>640x480)
        max_h = max(self.camera_heights) if isinstance(self.camera_heights, (list, tuple)) else int(self.camera_heights)
        max_w = max(self.camera_widths) if isinstance(self.camera_widths, (list, tuple)) else int(self.camera_widths)
        if max_h > 480 or max_w > 640:
            vis_elem = self.model.root.find("visual")
            if vis_elem is None:
                vis_elem = ET.SubElement(self.model.root, "visual")
            glob_elem = vis_elem.find("global")
            if glob_elem is None:
                glob_elem = ET.SubElement(vis_elem, "global")
            glob_elem.set("offwidth", str(max(640, int(max_w))))
            glob_elem.set("offheight", str(max(480, int(max_h))))

        # Reset nominal cache whenever a fresh MJCF model is compiled
        self._nominal_geom_records = []
        self._nominal_pillar_mass = None
        self._nominal_pillar_inertia = None

    def _setup_references(self):
        super()._setup_references()
        m = self.sim.model._model

        self.pillar_body_id = self.sim.model.body_name2id(self.pillar.root_body)
        self.coaster_body_id = self.sim.model.body_name2id("target_coaster")
        self.prop_body_id = self.sim.model.body_name2id("tilt_prop")
        self.occluder_body_id = self.sim.model.body_name2id("occluder_panel")
        self.pillar_joint_name = self.pillar.joints[0]

        # Cache true 1.0x nominal pillar geom dimensions & friction ONCE per compiled MjModel
        # (_setup_references runs on every soft reset(), so never overwrite from mutated MjModel!)
        if not self._nominal_geom_records:
            for gid in range(m.ngeom):
                if m.geom_bodyid[gid] == self.pillar_body_id:
                    self._nominal_geom_records.append(
                        {
                            "gid": gid,
                            "size": m.geom_size[gid].copy(),
                            "pos": m.geom_pos[gid].copy(),
                            "friction": m.geom_friction[gid].copy(),
                            "contype": int(m.geom_contype[gid]),
                        }
                    )
            self._nominal_pillar_mass = float(m.body_mass[self.pillar_body_id])
            self._nominal_pillar_inertia = m.body_inertia[self.pillar_body_id].copy()

    def _apply_pillar_scale_and_friction(self, size_scale: float, friction_scale: float) -> None:
        m = self.sim.model._model
        for rec in self._nominal_geom_records:
            gid = rec["gid"]
            new_size = rec["size"] * size_scale
            m.geom_size[gid] = new_size
            m.geom_pos[gid] = rec["pos"] * size_scale
            m.geom_rbound[gid] = float(np.linalg.norm(new_size))
            m.geom_aabb[gid, :3] = 0.0
            m.geom_aabb[gid, 3:] = new_size
            if rec["contype"] != 0:
                scaled_fric = rec["friction"].copy()
                scaled_fric[0] = rec["friction"][0] * friction_scale
                m.geom_friction[gid] = scaled_fric

        m.body_mass[self.pillar_body_id] = self._nominal_pillar_mass * (size_scale**3)
        m.body_inertia[self.pillar_body_id] = self._nominal_pillar_inertia * (size_scale**5)

    def _configure_episode_scene(self) -> None:
        cfg = self.get_active_suite_config()
        m = self.sim.model._model
        table_z = float(self.table_offset[2])

        # Sample physical scale & friction
        s_lo, s_hi = cfg["size_scale_range"]
        f_lo, f_hi = cfg["friction_scale_range"]
        size_scale = float(self.rng.uniform(s_lo, s_hi)) if s_hi > s_lo else float(s_lo)
        friction_scale = float(self.rng.uniform(f_lo, f_hi)) if f_hi > f_lo else float(f_lo)
        self._apply_pillar_scale_and_friction(size_scale, friction_scale)

        w = float(self.NOMINAL_HALF_SIZE[0] * size_scale)
        h = float(self.NOMINAL_HALF_SIZE[2] * size_scale)

        # Sample XY pickup position
        jitter_xy = self.rng.uniform(-0.018, 0.018, size=2)
        px = float(self.PICKUP_CENTER_XY[0] + jitter_xy[0])
        py = float(self.PICKUP_CENTER_XY[1] + jitter_xy[1])

        # Sample initial tilt
        t_lo, t_hi = cfg["tilt_deg_range"]
        target_tilt_deg = float(self.rng.uniform(t_lo, t_hi)) if t_hi > t_lo else float(t_lo)

        if target_tilt_deg <= 1e-3:
            # Upright placement, park prop under table
            m.body_pos[self.prop_body_id] = self.PARKED_POS
            m.body_quat[self.prop_body_id] = np.array([1.0, 0.0, 0.0, 0.0])
            yaw_rad = float(self.rng.uniform(-0.35, 0.35))
            pillar_quat = axis_angle_to_quat_wxyz(np.array([0.0, 0.0, 1.0]), yaw_rad)
            pz = table_z + h + 0.0005
            azimuth_rad = 0.0
        else:
            # Stably lean pillar at exact angle theta against horizontal prop cylinder
            theta = np.deg2rad(target_tilt_deg)
            # Choose lean direction in front-side hemisphere so arm approach from -X/-Y is unobstructed
            azimuth_rad = float(self.rng.uniform(-0.55, 0.55))  # leans predominantly toward +X (+/- ~31 deg)
            u_hat = np.array([np.cos(azimuth_rad), np.sin(azimuth_rad), 0.0], dtype=np.float64)
            rot_axis = np.array([-np.sin(azimuth_rad), np.cos(azimuth_rad), 0.0], dtype=np.float64)
            pillar_quat = axis_angle_to_quat_wxyz(rot_axis, theta)

            # Exact lowest-corner contact height + tangent cylinder placement
            pz = table_z + w * np.sin(theta) + h * np.cos(theta) + 0.0003
            zc = table_z + self.PROP_RADIUS
            uc_offset = (w + self.PROP_RADIUS + (zc - pz) * np.sin(theta)) / np.cos(theta)

            prop_xy = np.array([px, py]) + uc_offset * u_hat[:2]
            m.body_pos[self.prop_body_id] = np.array([prop_xy[0], prop_xy[1], zc], dtype=np.float64)
            # Rotate prop body around world Z by azimuth_rad so its local Y cylinder axis aligns with rot_axis
            m.body_quat[self.prop_body_id] = axis_angle_to_quat_wxyz(np.array([0.0, 0.0, 1.0]), azimuth_rad)

        # Configure occluder screen along optical ray from agentview [0.50, 0.00, 1.35] to pickup pillar
        occluder_enabled = bool(cfg["occluder_enabled"])
        if occluder_enabled:
            cam_pos = np.array([0.50, 0.00, 1.35], dtype=np.float64)
            obj_pos = np.array([px, py, table_z + 0.05], dtype=np.float64)
            t_ray = 0.365
            ray_pt = obj_pos + t_ray * (cam_pos - obj_pos)
            occ_y_jitter = float(self.rng.uniform(-0.008, 0.008))
            m.body_pos[self.occluder_body_id] = np.array(
                [ray_pt[0], ray_pt[1] + occ_y_jitter, table_z + 0.165],
                dtype=np.float64,
            )
            m.body_quat[self.occluder_body_id] = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            m.body_pos[self.occluder_body_id] = self.PARKED_POS
            m.body_quat[self.occluder_body_id] = np.array([1.0, 0.0, 0.0, 0.0])

        # Clear any residual actuator commands or external wrenches from prior episodes
        self.sim.data._data.ctrl[:] = 0.0
        self.sim.data._data.qfrc_applied[:] = 0.0
        self.sim.data._data.xfrc_applied[:] = 0.0

        # Place pillar joint qpos [x, y, z, qw, qx, qy, qz] and zero velocities
        self.sim.data.set_joint_qpos(
            self.pillar_joint_name,
            np.concatenate([np.array([px, py, pz], dtype=np.float64), pillar_quat]),
        )
        self.sim.data.set_joint_qvel(self.pillar_joint_name, np.zeros(6, dtype=np.float64))
        self.sim.forward()

        # Settle 20 physics sub-steps under gravity while holding robot joints steady
        init_robot_qpos = self.sim.data.qpos[self.robots[0]._ref_joint_pos_indexes].copy()
        for _ in range(20):
            self.sim.data.qpos[self.robots[0]._ref_joint_pos_indexes] = init_robot_qpos
            self.sim.data.qvel[self.robots[0]._ref_joint_vel_indexes] = 0.0
            self.sim.step()
        self.sim.forward()

        self.impulse_triggered = False
        self._pending_impulse_steps = 0
        self._pending_impulse_force = np.zeros(3, dtype=np.float64)

        self.episode_params = {
            "suite_name": self.suite_name,
            "target_tilt_deg": round(target_tilt_deg, 2),
            "settled_tilt_deg": round(self.get_pillar_tilt_deg(), 2),
            "tilt_azimuth_rad": round(azimuth_rad, 4),
            "size_scale": round(size_scale, 4),
            "friction_scale": round(friction_scale, 4),
            "occluder_enabled": occluder_enabled,
            "lateral_impulse": float(cfg["lateral_impulse"]),
            "initial_pillar_pos": self.get_pillar_pos().tolist(),
        }

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            self._configure_episode_scene()

    def step(self, action):
        # Check if lateral micro-impulse disturbance should trigger upon lifting pillar
        cfg_impulse = float(self.episode_params.get("lateral_impulse", 0.0))
        if cfg_impulse > 0.0 and not self.impulse_triggered:
            pillar_z = float(self.sim.data.body_xpos[self.pillar_body_id][2])
            if pillar_z > float(self.table_offset[2]) + 0.105:
                self.impulse_triggered = True
                self._pending_impulse_steps = 4
                angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
                self._pending_impulse_force = np.array(
                    [cfg_impulse * np.cos(angle), cfg_impulse * np.sin(angle), 0.0],
                    dtype=np.float64,
                )

        if self._pending_impulse_steps > 0:
            self.sim.data._data.xfrc_applied[self.pillar_body_id, :3] = self._pending_impulse_force
            # Also add slight torque perturbation to induce realistic in-hand / pre-place tilt
            self.sim.data._data.xfrc_applied[self.pillar_body_id, 3:5] = 0.035 * self._pending_impulse_force[:2]
            self._pending_impulse_steps -= 1
        else:
            self.sim.data._data.xfrc_applied[self.pillar_body_id, :] = 0.0

        obs, reward, done, info = super().step(action)
        if self._pending_impulse_steps == 0:
            self.sim.data._data.xfrc_applied[self.pillar_body_id, :] = 0.0

        info["task_metrics"] = self.get_task_metrics()
        info["success"] = bool(info["task_metrics"]["success"])
        return obs, reward, done, info

    def get_pillar_pos(self) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.pillar_body_id], dtype=np.float64)

    def get_pillar_xmat(self) -> np.ndarray:
        return np.array(self.sim.data.body_xmat[self.pillar_body_id], dtype=np.float64).reshape(3, 3)

    def get_pillar_tilt_deg(self) -> float:
        """Angle (0~180 deg) between pillar's local +Z (gold cap up) and world +Z."""
        rot = self.get_pillar_xmat()
        cos_theta = float(np.clip(rot[2, 2], -1.0, 1.0))
        return float(np.rad2deg(np.arccos(cos_theta)))

    def get_current_half_size(self) -> np.ndarray:
        scale = float(self.episode_params.get("size_scale", 1.0))
        return self.NOMINAL_HALF_SIZE * scale

    def get_target_coaster_pos(self) -> np.ndarray:
        coaster_top_z = float(self.table_offset[2] + 2.0 * self.COASTER_HALF_THICK)
        return np.array([self.TARGET_CENTER_XY[0], self.TARGET_CENTER_XY[1], coaster_top_z], dtype=np.float64)

    def get_task_metrics(self) -> Dict:
        pillar_pos = self.get_pillar_pos()
        target_pos = self.get_target_coaster_pos()
        tilt_deg = self.get_pillar_tilt_deg()
        half_h = float(self.get_current_half_size()[2])

        xy_dist = float(np.linalg.norm(pillar_pos[:2] - target_pos[:2]))
        rot = self.get_pillar_xmat()
        bottom_center = pillar_pos - half_h * rot[:, 2]
        height_above_coaster = float(bottom_center[2] - target_pos[2])

        grasping = bool(self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.pillar))
        is_on_coaster = (xy_dist < 0.042) and (abs(height_above_coaster) < 0.016)
        is_upright = tilt_deg < 10.0
        is_released = not grasping

        return {
            "suite_name": self.suite_name,
            "pillar_pos": pillar_pos.tolist(),
            "target_pos": target_pos.tolist(),
            "xy_dist_to_target": round(xy_dist, 5),
            "tilt_deg": round(tilt_deg, 3),
            "bottom_height_err": round(height_above_coaster, 5),
            "is_grasping": grasping,
            "is_on_coaster": is_on_coaster,
            "is_upright": is_upright,
            "is_released": is_released,
            "impulse_triggered": bool(self.impulse_triggered),
            "success": bool(is_on_coaster and is_upright and is_released),
        }

    def _check_success(self) -> bool:
        return self.get_task_metrics()["success"]

    def reward(self, action=None) -> float:
        metrics = self.get_task_metrics()
        if metrics["success"]:
            return float(self.reward_scale)
        if not self.reward_shaping:
            return 0.0

        dist_reach = self._gripper_to_target(
            gripper=self.robots[0].gripper,
            target=self.pillar.root_body,
            target_type="body",
            return_distance=True,
        )
        r_reach = 0.25 * (1.0 - np.tanh(8.0 * dist_reach))
        r_grasp = 0.25 if metrics["is_grasping"] else 0.0
        r_place = 0.30 * (1.0 - np.tanh(6.0 * metrics["xy_dist_to_target"]))
        r_upright = 0.20 * max(0.0, np.cos(np.deg2rad(metrics["tilt_deg"])))
        return float(self.reward_scale * (r_reach + r_grasp + r_place + r_upright) * 0.8)

    def _setup_observables(self):
        observables = super()._setup_observables()
        if self.use_object_obs:
            modality = "object"

            @sensor(modality=modality)
            def pillar_pos(obs_cache):
                return self.get_pillar_pos()

            @sensor(modality=modality)
            def pillar_quat(obs_cache):
                return convert_quat(np.array(self.sim.data.body_xquat[self.pillar_body_id]), to="xyzw")

            @sensor(modality=modality)
            def pillar_tilt_deg(obs_cache):
                return np.array([self.get_pillar_tilt_deg()], dtype=np.float64)

            @sensor(modality=modality)
            def target_coaster_pos(obs_cache):
                return self.get_target_coaster_pos()

            sensors = [pillar_pos, pillar_quat, pillar_tilt_deg, target_coaster_pos]
            for s in sensors:
                observables[s.__name__] = Observable(
                    name=s.__name__,
                    sensor=s,
                    sampling_rate=self.control_freq,
                )
        return observables


# Register in robosuite global registry
REGISTERED_ENVS["TiltRecoverPlace"] = TiltRecoverPlaceEnv
