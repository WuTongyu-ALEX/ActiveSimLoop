"""
Physical State Snapshot, Cloning & Domain Perturbation Utilities for ActiveSimLoop.

Uses MuJoCo 3.x native `mj_getState` / `mj_setState` (`mjSTATE_INTEGRATION | mjSTATE_WARMSTART`)
combined with per-episode MjModel physical parameter syncing and robosuite OSC_POSE controller
state synchronization to guarantee bit-exact (< 1e-12) multi-step trajectory reproduction
across main and headless Sim-in-the-Loop replica environments.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import mujoco
import numpy as np

from envs.win_platform import setup_windows_runtime

setup_windows_runtime()

SNAPSHOT_SPEC: int = int(mujoco.mjtState.mjSTATE_INTEGRATION) | int(mujoco.mjtState.mjSTATE_WARMSTART)


@dataclass
class PhysicsSnapshot:
    """Complete physical, geometric, and controller snapshot of a TiltRecoverPlaceEnv."""

    spec: int
    mj_state: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    qfrc_applied: np.ndarray
    xfrc_applied: np.ndarray

    # Dynamic MjModel physical arrays (for OOD size/friction/occluder/prop sync)
    geom_size: np.ndarray
    geom_pos: np.ndarray
    geom_rbound: np.ndarray
    geom_aabb: np.ndarray
    geom_friction: np.ndarray
    body_pos: np.ndarray
    body_quat: np.ndarray
    body_mass: np.ndarray
    body_inertia: np.ndarray

    # Controller & environment runtime metadata
    controller_state: Dict[str, Any] = field(default_factory=dict)
    gripper_state: Dict[str, Any] = field(default_factory=dict)
    env_meta: Dict[str, Any] = field(default_factory=dict)


_CONTROLLER_GOAL_ATTRS = (
    "goal_pos",
    "goal_ori",
    "initial_joint",
    "torques",
    "current_action",
    "goal",
)


def _capture_controller_dict(env) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not getattr(env, "robots", None):
        return out
    robot = env.robots[0]
    cc = getattr(robot, "composite_controller", None)
    if cc is None:
        return out
    for part_name, ctrl in getattr(cc, "part_controllers", {}).items():
        if hasattr(ctrl, "update"):
            ctrl.update(force=True)
        part_snap: Dict[str, Any] = {}
        for attr in _CONTROLLER_GOAL_ATTRS:
            if hasattr(ctrl, attr):
                val = getattr(ctrl, attr)
                part_snap[attr] = val.copy() if isinstance(val, np.ndarray) else copy.deepcopy(val)
        out[part_name] = part_snap
    return out


def _restore_controller_dict(env, snap_dict: Dict[str, Dict[str, Any]]) -> None:
    if not snap_dict or not getattr(env, "robots", None):
        return
    robot = env.robots[0]
    cc = getattr(robot, "composite_controller", None)
    if cc is None:
        return
    for part_name, part_snap in snap_dict.items():
        ctrl = cc.part_controllers.get(part_name)
        if ctrl is None:
            continue
        for attr, val in part_snap.items():
            if hasattr(ctrl, attr):
                setattr(ctrl, attr, val.copy() if isinstance(val, np.ndarray) else copy.deepcopy(val))


def _capture_gripper_dict(env) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not getattr(env, "robots", None):
        return out
    robot = env.robots[0]
    gripper = getattr(robot, "gripper", None)
    if isinstance(gripper, dict):
        for arm_name, grp in gripper.items():
            if hasattr(grp, "current_action"):
                ca = grp.current_action
                out[arm_name] = ca.copy() if isinstance(ca, np.ndarray) else copy.deepcopy(ca)
    elif gripper is not None and hasattr(gripper, "current_action"):
        ca = gripper.current_action
        out["default"] = ca.copy() if isinstance(ca, np.ndarray) else copy.deepcopy(ca)
    return out


def _restore_gripper_dict(env, grip_dict: Dict[str, Any]) -> None:
    if not grip_dict or not getattr(env, "robots", None):
        return
    robot = env.robots[0]
    gripper = getattr(robot, "gripper", None)
    if isinstance(gripper, dict):
        for arm_name, val in grip_dict.items():
            if arm_name in gripper and hasattr(gripper[arm_name], "current_action"):
                gripper[arm_name].current_action = val.copy() if isinstance(val, np.ndarray) else copy.deepcopy(val)
    elif gripper is not None and "default" in grip_dict:
        val = grip_dict["default"]
        gripper.current_action = val.copy() if isinstance(val, np.ndarray) else copy.deepcopy(val)


def export_snapshot(env) -> PhysicsSnapshot:
    """Export complete MuJoCo physics + model + controller snapshot from `env`."""
    m = env.sim.model._model
    d = env.sim.data._data
    # Ensure derived kinematics (xpos/xquat/xmat) are synchronized with current qpos after mj_step2
    mujoco.mj_forward(m, d)

    state_size = mujoco.mj_stateSize(m, SNAPSHOT_SPEC)
    mj_state = np.empty(state_size, dtype=np.float64)
    mujoco.mj_getState(m, d, mj_state, SNAPSHOT_SPEC)

    env_meta = {
        "suite_name": getattr(env, "suite_name", "ID-Clean"),
        "timestep": int(getattr(env, "timestep", 0)),
        "done": bool(getattr(env, "done", False)),
        "impulse_triggered": bool(getattr(env, "impulse_triggered", False)),
        "_pending_impulse_steps": int(getattr(env, "_pending_impulse_steps", 0)),
        "_pending_impulse_force": np.array(
            getattr(env, "_pending_impulse_force", np.zeros(3)), dtype=np.float64
        ).copy(),
        "episode_params": copy.deepcopy(getattr(env, "episode_params", {})),
    }

    return PhysicsSnapshot(
        spec=SNAPSHOT_SPEC,
        mj_state=mj_state,
        qpos=d.qpos.copy(),
        qvel=d.qvel.copy(),
        act=d.act.copy() if m.na > 0 else np.empty(0, dtype=np.float64),
        ctrl=d.ctrl.copy(),
        qfrc_applied=d.qfrc_applied.copy(),
        xfrc_applied=d.xfrc_applied.copy(),
        geom_size=m.geom_size.copy(),
        geom_pos=m.geom_pos.copy(),
        geom_rbound=m.geom_rbound.copy(),
        geom_aabb=m.geom_aabb.copy(),
        geom_friction=m.geom_friction.copy(),
        body_pos=m.body_pos.copy(),
        body_quat=m.body_quat.copy(),
        body_mass=m.body_mass.copy(),
        body_inertia=m.body_inertia.copy(),
        controller_state=_capture_controller_dict(env),
        gripper_state=_capture_gripper_dict(env),
        env_meta=env_meta,
    )


def restore_snapshot(env, snapshot: PhysicsSnapshot, sync_model: bool = True, forward: bool = True) -> None:
    """Restore `snapshot` into `env` (either the original environment or a replica)."""
    m = env.sim.model._model
    d = env.sim.data._data

    if sync_model:
        m.geom_size[:] = snapshot.geom_size
        m.geom_pos[:] = snapshot.geom_pos
        m.geom_rbound[:] = snapshot.geom_rbound
        m.geom_aabb[:] = snapshot.geom_aabb
        m.geom_friction[:] = snapshot.geom_friction
        m.body_pos[:] = snapshot.body_pos
        m.body_quat[:] = snapshot.body_quat
        m.body_mass[:] = snapshot.body_mass
        m.body_inertia[:] = snapshot.body_inertia

    mujoco.mj_setState(m, d, snapshot.mj_state, snapshot.spec)
    d.qfrc_applied[:] = snapshot.qfrc_applied
    d.xfrc_applied[:] = snapshot.xfrc_applied

    if forward:
        mujoco.mj_forward(m, d)

    _restore_controller_dict(env, snapshot.controller_state)
    _restore_gripper_dict(env, snapshot.gripper_state)

    meta = snapshot.env_meta
    if hasattr(env, "suite_name"):
        env.suite_name = meta["suite_name"]
    if hasattr(env, "timestep"):
        env.timestep = int(meta["timestep"])
    if hasattr(env, "done"):
        env.done = bool(meta["done"])
    if hasattr(env, "impulse_triggered"):
        env.impulse_triggered = bool(meta["impulse_triggered"])
    if hasattr(env, "_pending_impulse_steps"):
        env._pending_impulse_steps = int(meta["_pending_impulse_steps"])
    if hasattr(env, "_pending_impulse_force"):
        env._pending_impulse_force = meta["_pending_impulse_force"].copy()
    if hasattr(env, "episode_params"):
        env.episode_params = copy.deepcopy(meta["episode_params"])

    # Refresh controller kinematics, Jacobian, and mass matrix AFTER restoring qpos/qvel & goals
    if getattr(env, "robots", None):
        cc = getattr(env.robots[0], "composite_controller", None)
        if cc is not None:
            for ctrl in getattr(cc, "part_controllers", {}).values():
                if hasattr(ctrl, "update"):
                    ctrl.new_update = True
                    ctrl.update(force=True)


def apply_physics_perturbation(
    env,
    friction_jitter: float = 0.15,
    mass_jitter: float = 0.15,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, float]:
    """
    Inject mild physical parameter randomization onto the target pillar in a Sim-in-the-Loop
    replica environment to model real-world sim-to-sim / perception uncertainty.
    """
    if rng is None:
        rng = np.random.default_rng()

    m = env.sim.model._model
    pillar_bid = env.pillar_body_id

    f_mult = float(rng.uniform(1.0 - friction_jitter, 1.0 + friction_jitter))
    m_mult = float(rng.uniform(1.0 - mass_jitter, 1.0 + mass_jitter))

    for gid in range(m.ngeom):
        if m.geom_bodyid[gid] == pillar_bid and m.geom_contype[gid] != 0:
            m.geom_friction[gid, 0] = max(0.15, m.geom_friction[gid, 0] * f_mult)

    m.body_mass[pillar_bid] = max(0.01, m.body_mass[pillar_bid] * m_mult)
    m.body_inertia[pillar_bid] = np.maximum(1e-7, m.body_inertia[pillar_bid] * m_mult)
    mujoco.mj_forward(m, env.sim.data._data)

    return {"friction_multiplier": round(f_mult, 4), "mass_multiplier": round(m_mult, 4)}


def clone_state_to_replica(
    source,
    dst_env,
    inject_domain_rand: bool = False,
    friction_jitter: float = 0.15,
    mass_jitter: float = 0.15,
    rng: Optional[np.random.Generator] = None,
) -> Optional[Dict[str, float]]:
    """Sync either a live `env` or an exported `PhysicsSnapshot` to `dst_env`."""
    snapshot = source if isinstance(source, PhysicsSnapshot) else export_snapshot(source)
    restore_snapshot(dst_env, snapshot, sync_model=True, forward=True)
    if inject_domain_rand:
        return apply_physics_perturbation(
            dst_env,
            friction_jitter=friction_jitter,
            mass_jitter=mass_jitter,
            rng=rng,
        )
    return None


def compute_state_error(env_a, env_b) -> Dict[str, float]:
    """Compute max L-infinity physical discrepancy between two environments."""
    da = env_a.sim.data._data
    db = env_b.sim.data._data
    qpos_err = float(np.max(np.abs(da.qpos - db.qpos)))
    qvel_err = float(np.max(np.abs(da.qvel - db.qvel)))
    xpos_err = float(np.max(np.abs(da.xpos - db.xpos)))
    xquat_err = float(np.max(np.abs(da.xquat - db.xquat)))
    max_err = max(qpos_err, qvel_err, xpos_err, xquat_err)
    return {
        "qpos_max_err": qpos_err,
        "qvel_max_err": qvel_err,
        "body_xpos_max_err": xpos_err,
        "body_xquat_max_err": xquat_err,
        "overall_max_err": max_err,
    }
