# `ActiveSimLoop` 2027 具身智能实习简历包装（STAR 法则）与面试深挖 QA 手册

> **数据真实性声明**：本手册中引用的**每一项成功率、消融增益、物理失败削减比例、并行加速比与显存占用数据**，均 100% 严格取自本地真实跑出的落盘文件 `results/benchmark_results.json`（480 轮未见测试集：4 方法 × 3 工况 × 40 Episodes）与 `results/phase2/phase2_report.json`，零估算、零水分，面试官现场抽查仓库任意 CSV/JSON 均可逐行核对。

---

## 一、 可直接写入简历的项目描述（中英文双语 · STAR 法则）

### 版本 A：中文简历精炼高含金量版（适合一页纸算法/系统岗主力项目，推荐直接使用）

**ActiveSimLoop：面向分布外扰动与视觉遮挡的并行仿真预演与主动视觉闭环具身操作框架** ｜ *独立核心研发*
* **技术栈**：Python, PyTorch (`cu128` / `bf16`), MuJoCo 3.17, robosuite (Franka Panda `OSC_POSE`), RGB-D PointCloud (RANSAC/PCA), Diffusion Policy (DDIM), OpenAI-Compatible VLM, Multiprocessing, Docker
* **背景与痛点（Situation & Task）**：针对传统端到端模仿学习（Diffusion Policy）与开环 VLM 规划在面对**主视角完全遮挡、未知大倾角（$22^\circ\sim 45^\circ$）外力微扰及尺寸/摩擦分布外（OOD）偏移**时成功率骤降（实测 OOD 仅 `15.0%~21.2%`）且缺乏自主恢复能力的问题，设计并实现“主动腕部视觉重观测 + 无头并行物理预演（Sim-in-the-Loop）+ 柔顺操作恢复”长程闭环系统。
* **核心方案与技术创新（Action）**：
  1. **主动眼在手立体感知与 $SE(3)$ 柔顺控制**：基于标定手眼变换 $T_{\text{eef}\to\text{cam}}$ 与关节限位安全约束规划腕部相机绕障双目视点，融合多视角 RGB-D 点云（`17,406` 点）结合顶面局部 RANSAC 与 PCA 估计 6D 位姿与未知尺寸（遮挡下三维定位误差 **`1.71 mm`**、倾角误差 **`1.89°`**）；基于操作空间阻抗控制（`OSC_POSE`）实现防碰撞倾斜抓取、空中 $SO(3)$ 测地线扶正及刚体力臂补偿放置。
  2. **零显存并行仿真预演筛选器（`Sim-in-the-Loop`）**：利用 `mj_getState/mj_setState` 构建比特级一致物理状态快照（20 步闭环重放误差 **`0.00e+00`**），在关闭渲染的常驻多进程无头（Headless）MuJoCo 副本池中注入 **$\pm 15\%$ 摩擦/质量域随机化** 并解耦未来随机扰动，并行 Rollout 评估 $K=16$ 组候选动作动力学风险，在 **0 MB 显存开销** 下将预演耗时从串行 `12.97 s` 压缩至 **`2.19 s`（`5.93x` 加速）**。
  3. **公平模仿学习基线构建**：采集 60 条分布内专家轨迹（`7,320` 步），在单张 RTX 5070 (12GB) 上采用 `bf16` 混合精度从零实现双相机 Spatial-Softmax + FiLM 1D-UNet Diffusion Policy（训练峰值显存仅 **`566.0 MB`**，10 步 DDIM 均摊推理 `6.4~9.6 ms/step`）。
* **定量实验成果（Result）**：在 **480 轮未见种子消融评测**（4 方案 × 3 工况 × 40 Episodes）中，系统在 `ID-Clean` 保持 **`100.0%`** 成功率；在 `OOD-Tilt` 与 `OOD-Occluded` 工况下成功率分别达 **`80.0%`** 与 **`75.0%`**（OOD 平均 **`77.5%`**，较 Diffusion Policy 基线 **`21.2%`** 提升 **`+56.3` 个百分点**，较开环规划 **`15.0%`** 提升 **`+62.5` 个百分点**）；其中并行仿真预演提前剪枝 **`57.1%~58.5%`** 的倾倒/滑脱候选，将真实物理环境失败尝试次数大幅削减 **`55.1%`**（`OOD-Tilt`）与 **`27.9%`**（`OOD-Occluded`）。

---

### 版本 B：中文简历极简 3 行版（适合简历排版空间紧凑时使用）

* **主动感知与柔顺恢复**：构建 `OBSERVE-PLAN-SIM_VERIFY-EXECUTE-RECOVER` 闭环架构，在第三人称相机 100% 遮挡下自主驱动腕部相机绕障双目重观测（多视角 RGB-D 点云 6D 位姿定位误差 **`1.71 mm / 1.89°`**），结合 `OSC_POSE` 操作空间阻抗控制实现倾斜抓取、手内 $SO(3)$ 测地线扶正与力臂补偿精准放置。
* **零显存并行仿真预演（Sim-in-the-Loop）**：基于 `mj_getState/mj_setState` 物理与控制器雅可比同步（20 步重放误差 **`0.00e+00`**）及 $\pm 15\%$ 摩擦/质量域随机化，在 8 进程无头物理池中并行评估 $K=16$ 组候选轨迹（**0 MB 显存开销**，耗时 `12.97 s -> 2.19 s`，**`5.93x` 加速**），提前拦截 **`57.1%~58.5%`** 倾倒/滑脱动作。
* **480 轮严格消融验证**：独立实现 `bf16` 双相机 Diffusion Policy 基线（训练峰值显存 **`566.0 MB`**）；在 3 类工况 × 4 组方案共 480 轮未见评测中，将 OOD 平均成功率从 Diffusion Policy 的 **`21.2%`**（开环 **`15.0%`**）提升至 **`77.5%`**（大倾角工况达 **`80.0%`**），真实物理失败尝试削减 **`55.1%`**。

---

### Version C: English Resume Bullet Points (STAR Method — Ready for International / Bilingual Embodied AI CVs)

**ActiveSimLoop: Closed-Loop Robotic Manipulation via Parallel Sim-in-the-Loop Verification & Active Wrist Perception**
* **Situation & Task**: End-to-end visuomotor policies (Diffusion Policy) and open-loop VLM planners suffer severe performance collapse (**`21.2%`** and **`15.0%`** OOD success rates) under 100% 3rd-person visual occlusion, steep initial tilts ($22^\circ\text{--}45^\circ$), mid-lift external impulses, and $\pm 20\%$ geometry / $\pm 30\%$ friction shifts. Built a closed-loop manipulation framework on Franka Panda (`OSC_POSE`, MuJoCo 3.17 / robosuite) natively on Windows + NVIDIA RTX 5070 (12GB).
* **Action (Active Perception & $SE(3)$ Control)**: Engineered a 100% sensor-driven RGB-D & proprioceptive state monitor and a joint-limit-safe Hand-Eye stereo viewpoint planner (`ActiveViewPlanner`) that maneuvers the wrist camera around physical occluders, fusing `17,406+` 3D points via top-cap RANSAC & PCA (**`1.71 mm`** position / **`1.89°`** tilt accuracy); formulated compliant `OSC_POSE` skill primitives with mid-air $SO(3)$ geodesic uprighting and rigid lever-arm placement compensation.
* **Action (0-VRAM Parallel Sim-in-the-Loop Verifier)**: Designed a bit-exact physics & controller Jacobian snapshot synchronizer (`0.00e+00` 20-step error) driving persistent headless MuJoCo worker processes (`0 MB` GPU VRAM) with $\pm 15\%$ friction/mass domain randomization and decoupled disturbance RNGs, compressing $K=16$ long-horizon candidate rollouts from `12.97 s` to **`2.19 s` (`5.93x` speedup)**.
* **Result**: Across a **480-episode unseen benchmark** (4 methods × 3 suites × 40 episodes) against a custom `bf16` Dual-Camera Spatial-Softmax Diffusion Policy baseline (**`566.0 MB`** peak training VRAM), achieved **`100.0%`** on `ID-Clean`, **`80.0%`** on `OOD-Tilt`, and **`75.0%`** on `OOD-Occluded` (**`77.5%`** OOD mean, **`+56.3%`** absolute gain over Diffusion Policy), while pruning **`57.1%--58.5%`** risky virtual candidates and cutting physical failed attempts by **`55.1%`** on `OOD-Tilt`.

---

## 二、 面试官深挖技术 QA 清单（10 大高频追问与满分回答模板）

### Q1：请用 1 分钟概括 `ActiveSimLoop` 相比传统 VLA / Diffusion Policy 和传统 TAMP 的核心区别是什么？
* **回答要点**：
  * 传统端到端模仿学习（如我们实测的 `Baseline-IL` Diffusion Policy）把视觉到动作做成黑盒映射，分布内 `ID-Clean` 高达 `97.5%`，但一旦遇到未见过的第三人称挡板遮挡或 `35°+` 大倾角微扰，动作块（Action Chunk）开环执行无法纠偏，OOD 平均成功率跌至 `21.2%`。
  * 传统开环 VLM 规划（`Baseline-OpenLoop`）只有高层的“抓-放”符号指令，既不会主动移动腕部相机绕开遮挡，也不知道连续参数（如手腕倾斜对齐率 `align_ratio`、沿轴抓取高度 `axial_offset`）会不会撞到支撑杆或导致落地倾倒（OOD 仅 `15.0%`）。
  * `ActiveSimLoop` 走的是 **后 GPT-Ada 在线闭环范式**：用 **主动腕部立体感知** 解决“观测受限/部分可观（POMDP）”，把 OOD 成功率拉升到 `61.2%`；再用 **带域随机化的并行无头物理预演（`Sim-in-the-Loop`）** 在真正触碰物体前淘汰近 60% 的碰撞/滑脱参数，把真实环境试错代价砍半（`OOD-Tilt` 失败尝试减少 `55.1%`），最终将 OOD 平均成功率推至 **`77.5%`**（`OOD-Tilt` **`80.0%`**）。

---

### Q2：你的 `Sim-in-the-Loop` 是在仿真里验证仿真，有没有“作弊（偷看真实物理参数或未来随机外力）”？迁移到真机怎么用？
* **回答要点**（面试必考核心！）：
  1. **零特权感知输入**：$K=16$ 个候选轨迹的中心坐标、倾角、方位角和估计尺寸 100% 来自双相机 RGB-D 点云分割与 RANSAC/PCA 估计（`VisualStateMonitor` 不读取任何 `sim.data.body_xpos/xmat`）。
  2. **$\pm 15\%$ 物理域随机化（Domain Randomization）**：副本同步状态后，立即通过 `apply_physics_perturbation` 对目标摩擦系数与质量/转动惯量注入独立 $\pm 15\%$ 随机扰动。这意味着那些“刚好卡在摩擦极限边缘不滑脱”的脆弱抓取会在预演中暴露失败并被扣分淘汰。
  3. **因果随机数隔离（Causal RNG Decoupling）**：真实环境在柱体抬升过 `10.5 cm` 时会触发随机方向（$0\sim 2\pi$）的侧向微冲量；我们在每个预演副本中强制重置了独立的 `replica_env.rng`，副本绝对无法预知真实环境未来冲量的方向。
  4. **真机迁移路径**：详见 `docs/ros2_architecture.md`。真机上机械臂关节角 $q, \dot{q}$ 直接取自 `franka_robot_state_broadcaster`，目标物体由 RGB-D 6D 位姿估计重建为刚体代理（Digital Twin Proxy）写入无头 MuJoCo 即可运行同一套 $K=16$ 预演服务。

---

### Q3：为什么并行预演引擎选了 `mj_getState/mj_setState` 常驻多进程 CPU 无头池，而不是 GPU 上的 `mujoco-warp`？
* **回答要点**：
  * 我们在 RTX 5070 (`sm_120`) 上对完整 Franka Panda 场景做过实测基准：第一，Panda 夹爪包含多个非凸网格碰撞体，`mujoco-warp` 首次 JIT 编译凸包 CCD 内核需 ~91 秒，且复杂网格接触易触发默认 `njmax=64` 约束溢出；第二，我们的控制器是 20Hz 操作空间阻抗控制（`OSC_POSE`），每步需更新雅可比 $J(q)$ 与关节空间惯量矩阵 $M(q)$，若物理在 GPU、控制在 CPU，对于 $K=16$ 这种中小批量（Small-Batch Rollout），每拍 `PCIe Host <-> Device` 同步延迟反而高于计算本身。
  * 采用 **常驻 Windows `spawn` 多进程无头副本（`has_offscreen_renderer=False` + 跳过 16 项 Python 观测字典构造的 `_step_physics_fast`）**：**显存占用严格为 0 MB**，与主环境接触动力学 100% 比特级一致，且在 8 进程下实现了 **`5.93x` 加速**（`12.97 s -> 2.19 s` 完成 16 条各约 4,750 个 500Hz 物理子步的完整抓取-扶正-放置预演）。

---

### Q4：在实现 `mj_getState / mj_setState` 状态快照和 `robosuite` 跨轮重置时，你踩过最深的底层 Bug 是什么？怎么定位并解决的？
* **回答要点**（展现极强动手排障能力的杀手锏）：
  * **坑 1：MuJoCo 派生运动学 1 子步滞后与 `OSC_POSE` 雅可比缓存过期**。MuJoCo 的 `mj_step2` 更新完广义坐标 `qpos/qvel` 后，派生笛卡尔位姿 `xpos/xmat` 仍停留在积分前一步；且 `robosuite` 的 `OSC_POSE` 控制器缓存了上一拍的 `J_full` 和 `mass_matrix`。早期如果在 `restore_snapshot` 后直接用旧字典覆盖 `ctrl` 缓存，第一拍控制子步会用上一轮残留的雅可比矩阵算出 `37 N·m` 的异常力矩尖峰把柱体打飞。**解法**：导出前强制 `mj_forward`，恢复时仅恢复 `goal_pos/goal_ori` 等目标态，**最后一步强制调用 `ctrl.update(force=True)`** 刷新当前 `qpos` 下的真实雅可比与质量矩阵，实现 20 步双环境闭环重放最大误差严格等于 **`0.00e+00`**。
  * **坑 2：`robosuite` 软重置（Soft Reset）尺寸累乘随机游走**。`robosuite` 在每次 `env.reset()` 时都会调用 `_setup_references()`；若在其中每次重新读取 `m.geom_size` 作为基准尺寸，在连续跑 40 轮 `OOD-Occluded`（$\pm 20\%$ 尺寸缩放）时，几何尺寸会发生 $\prod_{t=1}^{40} s_t$ 的随机游走累乘漂移。**解法**：仅在 `_load_model()` 编译全新 `MjModel` 时锁定一次 `1.0x` 基准几何记录，彻底消除跨百轮评测的几何漂移。

---

### Q5：腕部相机主动感知（`ActiveViewPlanner`）为什么不能直接用简单的 `lookAt` 旋转矩阵让相机正对目标？
* **回答要点**：
  * 我们在实测 Franka Panda 运动学时发现：**Panda 第 6 关节（腕部侧滚轴）具有显著的非对称关节限位**。当末端垂直朝下并试图向世界坐标系 `+Y` 方向大幅侧倾手腕（`z_g[1] > +0.04`）时，Joint 6 会直接撞上硬件限位，导致操作空间阻抗控制器 `OSC_POSE` 在零空间与笛卡尔空间产生耦合漂移，甚至使开放手指在移动扫视途中刮碰到 `1.20x` 放大后的高柱体顶盖（最高达 `12.48 cm`）。
  * **解法**：第一，利用精确标定的手眼外参偏置 `HAND_EYE_OFFSET_LOCAL = [0, +0.050, -0.097] m` 反解末端位姿；第二，在 `build_lookat_wrist_orientation` 中非对称限幅侧滚分量 `z_g[1] ∈ [-0.32, +0.03]`，将双目立体观测点布置在完全无遮挡且远离关节限位的 `-X` 半球（`rear_oblique_stereo` + `side_oblique_stereo`），并将安全扫视底高抬升至桌面以上 `17.5 cm`（相机高 `28.5 cm`），实现 100% 零碰撞、零限位饱和的立体点云融合。

---

### Q6：在 `OOD-Occluded` 中，柱体顶部的金色区域是一个有厚度的 3D 方盒（既有顶面也有四个侧面），斜视点云用 RANSAC 拟合顶面法向量时怎么防止拟合到“侧面+顶面”的斜切假平面？
* **回答要点**：
  * 这是我们在调试 `Seed 52003`（真实倾角 `38.4°`）时抓到的一个真实几何感知 Bug：当腕部相机从 `-X` 侧上方斜视向 `+X` 倾斜的柱体时，金色顶盖朝向相机的 `-X` 侧壁与顶面同时可见；普通 RANSAC 会在侧壁下缘与顶面上缘之间切出一个内点数更多的**近似水平假平面（误判倾角 `0.5°`）**。
  * **解法**：先利用红体与金盖质心连线得到粗轴向先验 $\hat{d}_{\text{hint}} = \text{normalize}(\text{median}(P_{\text{gold}}) - \text{median}(P_{\text{red}}))$，沿 $\hat{d}_{\text{hint}}$ 截取投影排在前 `48%` 的上半段点集过滤掉金盖侧壁裙边，再在 RANSAC 中施加方向一致性约束 $\langle \hat{n}, \hat{d}_{\text{hint}} \rangle \ge 0.90$；而当柱体彻底倒平（$\hat{d}_{\text{hint},z} \le 0.35$，倾角 $>70^\circ$）时自动无缝切换为整体点云 3D SVD/PCA 主轴估计，实现了 $0^\circ \sim 95^\circ$ 全倾角区间稳定估计。

---

### Q7：抓取倾斜柱体并在空中受到 `0.24 N` 侧向冲量后，手内扶正（In-Hand Uprighting）和放置为什么不会因为握持偏心导致放偏？
* **回答要点**：
  * 为了避开底部的水平支撑圆柱，系统往往选择偏上轴向位置抓取（例如距离柱体质心沿轴向偏置 `+2.1 cm`）。此时手指夹持中心 `clamp_pos` 与柱体质心 `pillar_pos` 之间存在三维刚体力臂向量。当机械臂在空中执行最小测地线旋转 $R_{\text{up}} = \exp([\hat{\omega}]_\times \theta) R_{\text{cur}}$ 将柱体扶正到世界 `+Z` 垂直方向时，柱体质心会绕指尖发生圆弧摆动！
  * 此外，手指闭合夹住柱体后，手爪自身会严重遮挡点云，若此时重跑视觉分割反而引入法向噪声。因此我们在夹爪闭合锁紧瞬间锁定局部刚体变换：
    $$u_{\text{local}} = R_{\text{clamp}}^\top \hat{u}_{\text{init}}, \qquad d_{\text{local}} = R_{\text{clamp}}^\top (p_{\text{pillar}} - p_{\text{clamp}})$$
    扶正到位后，实时读取当前末端姿态 $R_{\text{up}}$ 计算世界系下精确力臂偏移 $\Delta p_{\text{world}} = R_{\text{up}} d_{\text{local}}$，对放置目标 $(x, y, z)$ 进行全自由度刚体补偿（`ID-Clean` 放置中心误差低至 **`0.5 mm`**，`OOD` 成功样本误差仅 **`~3 mm`**），释放回撤后再做无遮挡视觉终检。

---

### Q8：你从零实现的 `Baseline-IL`（Diffusion Policy）采用了哪些关键架构设计，为什么在 RTX 5070 12GB 上训练显存不到 600 MB 且 `ID-Clean` 能达到 `97.5%`？
* **回答要点**：
  * 严格遵循 Chi et al. (*Diffusion Policy*) 的核心有效设计并针对 12GB 显存做了轻量化工程优化：
    1. **双视角空间特征保留**：对 `agentview` 与 `robot0_eye_in_hand` 两路 `128×128` 图像采用 **GroupNorm CNN + Spatial-Softmax 2D 关键点期望层**（而非破坏空间坐标精度的 Global Average Pooling），直接提取毫末级视觉空间坐标特征，并与 9 维本体感知（EEF 位姿 + 夹爪开度）拼接（`obs_horizon = 2`）。
    2. **动作块条件去噪**：采用 **FiLM 调制的一维时序残差 U-Net（1D Temporal Conv Residual U-Net，总参数量 `4.39M`）** 预测未来 `pred_horizon = 16` 步动作噪声，滚动执行前 `exec_horizon = 8` 步（Receding-Horizon Action Chunking），训练配合余弦噪声调度（100 步 DDPM）与 EMA 权重平滑，推理由 **10 步确定性 DDIM** 加速至均摊 `6.4~9.6 ms/step`。
    3. **专家轨迹确定性节拍（Fixed-Cadence Demos）** 与 **`bf16` 混合精度**：采集专家轨迹时对齐各阶段插值步数以消除马尔可夫多峰停顿歧义，开启 Blackwell 原生 `torch.amp.autocast('cuda', dtype=torch.bfloat16)`（`batch_size=64`），120 Epochs 训练损失从 `0.2057` 收敛至 `0.0024`，实测峰值保留显存仅 **`566.0 MB`**。

---

### Q9：在 Windows 原生中文路径工作区下开发 C++/CUDA 具身仿真栈，你解决了哪些跨平台底层工程兼容性问题？
* **回答要点**：
  * 统一封装在 `envs/win_platform.py` 中，实现了对业务代码零侵入的跨平台透明兼容：
    1. **C++ ANSI 文件句柄中文路径崩溃**：MuJoCo 底层 `mj_loadXML`、NVIDIA Warp NVRTC 头文件加载及 OpenCV `cv2.imwrite` 在 Windows 下调用窄字符 `fopen`，遇到含中文的工作区路径会报 `File not found` 或静默写盘失败。我们拦截 `mjModel.from_xml_string`，将外部网格与纹理二进制读入内存 **MuJoCo VFS `assets` 字典**（改写为纯 ASCII 虚拟键并保留原始 `basename` 以维持 MuJoCo 默认网格命名推断），并将图像落盘统一替换为支持 UTF-16 的 `imageio.imwrite`。
    2. **多线程/多实例离屏 OpenGL 上下文解绑黑屏**：`robosuite` 软重置销毁旧 `MjSim` 触发 GC 时会解绑当前线程 WGL 上下文导致后续渲染全黑；我们在 `MjRenderContext.render / read_pixels` 前注入 `gl_ctx.make_current()` 钩子，并在 `>480p` 高清录制时自动动态扩容 MJCF `<visual><global offwidth offheight/>` 帧缓冲。
    3. **MuJoCo 3.17 与 `robosuite 1.5.2` API 桥接**：无损映射了 MuJoCo 3.17 移除的 `MjData.qM` 属性及 `mj_fullM` 参数顺序变更。

---

### Q10：如果给你更多时间或算力，这个项目的下一步演进方向（Future Work）是什么？
* **回答要点**：
  1. **System 1 闭环蒸馏（Guided Policy Distillation）**：把 `ActiveSimLoop`（主动腕部感知 + $K=16$ `Sim-in-the-Loop` 筛选出的高分成功恢复轨迹）作为**自动化数据飞轮（Data Flywheel）**，批量自动采集上千条包含遮挡绕障与倾倒自愈的 OOD 恢复轨迹，蒸馏回 Diffusion Policy / VLA 模型，使其在无需在线等待 `2.19 s` 仿真预演的情况下也能内化主动感知与恢复能力。
  2. **非刚体 / 杂乱堆叠场景的数字孪生重建**：接入 `SAM2 + FoundationPose` 或 3D Gaussian Splatting 网格重建，将当前参数化柱体推广到任意未知几何日常物体的无头物理代理同步，并在物理 Franka Research 3 上完成真机闭环部署。
