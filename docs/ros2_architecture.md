# ROS 2 真机节点化部署与数字孪生迁移架构（`ActiveSimLoop`）

尽管 **`ActiveSimLoop`** 在开发阶段采用 **Windows 10/11 原生架构**（零 Linux 编译阻塞）以充分利用桌面端 RTX 5070 12GB 进行高频迭代，但仓库内所有 Python 模块均严格按照真实机器人 **ROS 2（Humble / Jazzy）** 的话题（Topic）、服务（Service）与动作（Action）边界进行解耦，可直接平滑迁移至物理 **Franka Research 3（`franka_ros2`）** 真机工作站。

---

## 1. 多速率真机 ROS 2 节点拓扑图

```mermaid
flowchart TB
    subgraph Sensors["真机传感器层（30 Hz RGB-D + 1000 Hz 本体状态）"]
        CAM_EXT["/cam_agentview/rgbd<br/>(Intel RealSense D435i，固定第三人称相机)"]
        CAM_WRIST["/cam_wrist/rgbd<br/>(Intel RealSense D405，腕部眼在手相机)"]
        FRANKA_STATE["/franka_robot_state_broadcaster/robot_states<br/>(关节角 q / 速度 dq / 末端位姿 O_T_EE / 夹爪开度)"]
    end

    subgraph Perception["感知层（perception/）"]
        MON_NODE["state_monitor_node<br/>(多视角 TF2 点云融合 + RANSAC/PCA 6D 位姿与滑脱估计)"]
        NBV_SRV["active_view_planner_node<br/>(基于手眼外参 T_ee_cam 的绕障双目视点规划服务)"]
    end

    subgraph Deliberation["System 2 决策与数字孪生预演层（planner/ + sim_verifier/）"]
        AGENT_FSM["closed_loop_agent_node<br/>(生命周期状态机：OBSERVE -> PLAN -> SIM_VERIFY -> EXECUTE -> RECOVER)"]
        VLM_NODE["vlm_planner_service<br/>(云端 OpenAI 兼容 VLM 规划服务 / 本地确定性兜底)"]
        SIM_SRV["rollout_verifier_server<br/>(8 进程常驻无头 MuJoCo 池，K=16 域随机化物理预演)"]
    end

    subgraph Control["实时底层控制层（controllers/ + ros2_control）"]
        SKILL_ACT["osc_skill_action_server (20 Hz)<br/>(SE(3) 路径插值、倾斜对齐抓取、空中 SO(3) 测地线扶正)"]
        OSC_RT["cartesian_impedance_controller (1000 Hz C++ ros2_control)<br/>(操作空间柔顺阻抗力矩控制：tau = J^T (Kp e + Kd de) + 零空间 + 科氏力补偿)"]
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

## 2. 仓库模块到 ROS 2 节点的 1 对 1 接口映射

| `ActiveSimLoop` 源码模块 | 目标 ROS 2 节点 / 组件 | 通信原语 | 运行频率 |
| :--- | :--- | :--- | :---: |
| `perception/state_monitor.py`（`VisualStateMonitor`） | `activesimloop_perception/state_monitor_node` | 发布 `PerceivedState.msg`（6D 位姿、尺寸估计、遮挡与滑脱标志） | `15 ~ 30 Hz` |
| `perception/active_view.py`（`ActiveViewPlanner`） | `activesimloop_perception/active_view_node` | 提供 `GenerateStereoViews.srv`（调用 TF2 `panda_hand_tcp -> d405_optical_frame`） | 按需触发 |
| `planner/vlm_client.py`（`VLMPlannerClient`） | `activesimloop_planner/vlm_client_node` | 异步 `QuerySystem2.srv`（云端 HTTPS 调用多模态 VLM，本地 0 显存） | `0.5 ~ 2 Hz` |
| `sim_verifier/rollout_verifier.py`（`RolloutVerifier`） | `activesimloop_verifier/rollout_verifier_node` | 提供 `VerifyGraspCandidates.srv`（$K=16$ 并行无头预演耗时 `~2.19 s`） | 按需触发 |
| `controllers/skill_primitives.py` | `activesimloop_control/skill_action_server` | `ExecuteManipulationSkill.action` 流式下发 $SE(3)$ 笛卡尔目标位姿 | `20 Hz` |
| `robosuite` `OSC_POSE`（仿真 500 Hz） | `franka_ros2` `CartesianImpedanceController` | `ros2_control` 实时力矩指令接口（`libfranka` FCI） | `1000 Hz` |

---

## 3. Sim-to-Real 数字孪生代理同步协议（`mj_setState` Proxy）

在仿真评测中，`envs/state_sync.py` 将主环境的精确物理状态（`mjSTATE_INTEGRATION | mjSTATE_WARMSTART`）同步至 $K=16$ 无头副本池，并注入 **$\pm 15\%$ 摩擦与质量域随机化** 及独立扰动随机种子以防因果泄露。

迁移至物理 Franka Research 3 真机时，`state_sync.py` 切换为 **Real-to-Sim 刚体代理模式**：
1. **机械臂与夹爪状态同步**：直接订阅 `/franka_robot_state_broadcaster/robot_states` 的实时关节角 `q[0..6]`、角速度 `dq[0..6]` 及 `/panda_gripper/joint_states` 夹爪开度，写入无头 MuJoCo 代理的 `d.qpos[:9]`、`d.qvel[:9]`，随后调用 `ctrl.update(force=True)` 同步质量矩阵 $M(q)$ 与雅可比矩阵 $J(q)$。
2. **目标物体与障碍物重建**：由 `VisualStateMonitor` 融合多视角 RGB-D 点云得到的 `est_pillar_pos`、`est_pillar_axis`、`est_half_size`（在复杂桌面杂乱场景中可替换为 `SAM2 + FoundationPose` 或 AprilTag/ICP 网格估计），写入无头 MuJoCo 代理的自由关节 `qpos` 与几何尺寸 `m.geom_size`。
3. **面向真机不确定性的域随机化裕度**：$K=16$ 组候选在扰动后的摩擦系数（$\mu \in [0.85\hat{\mu}, 1.15\hat{\mu}]$）与物体质量（$m \in [0.85\hat{m}, 1.15\hat{m}]$）下并行预演，确保最终下发给真机 `CartesianImpedanceController` 的抓取点与空中 $SO(3)$ 扶正轨迹对感知误差和接触建模误差均具备足够的安全裕度。
