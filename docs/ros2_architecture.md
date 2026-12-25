# ROS 2 Node-Oriented Sim-to-Real Architecture (`ActiveSimLoop`)

Although **`ActiveSimLoop`** runs 100% natively on Windows 10/11 (zero Linux compilation dependencies) for rapid algorithm iteration on desktop GPUs (e.g., NVIDIA RTX 5070 12GB `sm_120`), every module in this repository is strictly decoupled along real-robot **ROS 2 (Humble / Jazzy)** message, service, and action boundaries so the closed-loop stack migrates directly to a physical **Franka Research 3 (`franka_ros2`)** cell.

---

## 1. Multi-Rate Real-Robot Node Graph

```mermaid
flowchart TB
    subgraph Sensors["Hardware Sensors (30 Hz RGB-D + 1000 Hz Proprioception)"]
        CAM_EXT["/cam_agentview/rgbd<br/>(Intel RealSense D435i, Fixed 3rd-Person)"]
        CAM_WRIST["/cam_wrist/rgbd<br/>(Intel RealSense D405, Eye-in-Hand)"]
        FRANKA_STATE["/franka_robot_state_broadcaster/robot_states<br/>(q, dq, O_T_EE, tau_ext_hat_filtered, gripper_width)"]
    end

    subgraph Perception["Perception Layer (perception/)"]
        MON_NODE["state_monitor_node<br/>(Multi-View TF2 PointCloud Fusion + RANSAC/PCA 6D Pose)"]
        NBV_SRV["active_view_planner_node<br/>(Hand-Eye T_ee_cam Stereo Viewpoint Service)"]
    end

    subgraph Deliberation["System 2 & Digital-Twin Verification (planner/ + sim_verifier/)"]
        AGENT_FSM["closed_loop_agent_node<br/>(Lifecycle FSM: OBSERVE -> PLAN -> SIM_VERIFY -> EXECUTE -> RECOVER)"]
        VLM_NODE["vlm_planner_service<br/>(Cloud OpenAI-Compatible VLM API / Deterministic Fallback)"]
        SIM_SRV["rollout_verifier_server<br/>(8x Persistent Headless MuJoCo Workers, K=16 Domain-Randomized Rollouts)"]
    end

    subgraph Control["Real-Time Control Layer (controllers/ + ros2_control)"]
        SKILL_ACT["osc_skill_action_server (20 Hz)<br/>(SE(3) Waypoints, Aligned Grasp, Geodesic In-Hand Uprighting)"]
        OSC_RT["cartesian_impedance_controller (1000 Hz C++ ros2_control)<br/>(tau = J^T (K_p e + K_d de) + N(q) tau_null + coriolis)"]
    end

    CAM_EXT --> MON_NODE
    CAM_WRIST --> MON_NODE
    FRANKA_STATE --> MON_NODE
    MON_NODE -->|PerceivedState.msg| AGENT_FSM
    AGENT_FSM <-->|GetNextBestViews.srv| NBV_SRV
    AGENT_FSM <-->|PlanSkill.srv| VLM_NODE
    AGENT_FSM <-->|VerifyCandidates.srv| SIM_SRV
    AGENT_FSM -->|ExecuteSkill.action| SKILL_ACT
    SKILL_ACT -->|PoseStamped 20 Hz| OSC_RT
```

---

## 2. Module-to-ROS 2 Interface Mapping

| Python Module in `ActiveSimLoop` | Target ROS 2 Node / Component | Communication Primitive | Real-Time Rate |
| :--- | :--- | :--- | :---: |
| `perception/state_monitor.py` (`VisualStateMonitor`) | `activesimloop_perception/state_monitor_node` | Publishes `PerceivedState.msg` (6D pose, scale, occlusion & slip flags) | `15 ~ 30 Hz` |
| `perception/active_view.py` (`ActiveViewPlanner`) | `activesimloop_perception/active_view_node` | `GenerateStereoViews.srv` using TF2 `panda_hand_tcp -> d405_optical_frame` | On-Demand |
| `planner/vlm_client.py` (`VLMPlannerClient`) | `activesimloop_planner/vlm_client_node` | Async `QuerySystem2.srv` (Cloud VLM over HTTPS, 0 local GPU VRAM) | `0.5 ~ 2 Hz` |
| `sim_verifier/rollout_verifier.py` (`RolloutVerifier`) | `activesimloop_verifier/rollout_verifier_node` | `VerifyGraspCandidates.srv` ($K=16$ parallel headless rollouts in `~2.19 s`) | On-Demand |
| `controllers/skill_primitives.py` | `activesimloop_control/skill_action_server` | `ExecuteManipulationSkill.action` streaming $SE(3)$ Cartesian setpoints | `20 Hz` |
| `robosuite` `OSC_POSE` (500 Hz Sim) | `franka_ros2` `CartesianImpedanceController` | `ros2_control` real-time torque command interface (`libfranka` FCI) | `1000 Hz` |

---

## 3. Sim-to-Real Digital Twin Synchronization (`mj_setState` Proxy)

In simulation, `envs/state_sync.py` synchronizes the exact MuJoCo state (`mjSTATE_INTEGRATION | mjSTATE_WARMSTART`) to the $K=16$ headless worker processes while injecting **$\pm 15\%$ friction and mass domain randomization** and decoupling future external disturbance RNGs (preventing causal leakage).

On a physical Franka Research 3 robot, `state_sync.py` operates in **Real-to-Sim Proxy Mode**:
1. **Robot Arm & Gripper State**: Read directly from `/franka_robot_state_broadcaster/robot_states` (`q[0..6]`, `dq[0..6]`, and `/panda_gripper/joint_states` finger width) and written into the headless MuJoCo proxy `d.qpos[:9]`, `d.qvel[:9]`, followed by `ctrl.update(force=True)` to synchronize $M(q)$ and $J(q)$.
2. **Target Object & Obstacle Proxy**: Reconstructed from `VisualStateMonitor`'s fused multi-view RGB-D point cloud (`est_pillar_pos`, `est_pillar_axis`, `est_half_size` / `SAM2 + FoundationPose` or AprilTag/ICP mesh proxy in cluttered real scenes) and written into the free-joint `qpos` + `m.geom_size` of the headless MuJoCo proxy.
3. **Domain-Randomized Safety Margin**: Each of the $K=16$ candidates is rolled out under perturbed contact friction ($\mu \in [0.85\hat{\mu}, 1.15\hat{\mu}]$) and object mass ($m \in [0.85\hat{m}, 1.15\hat{m}]$), ensuring the selected grasp and $SO(3)$ reorientation trajectory remain collision-free and slip-free under real-world perception and contact-modeling uncertainty.
