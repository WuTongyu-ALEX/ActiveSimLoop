# ActiveSimLoop

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**面向分布外（OOD）扰动与视觉遮挡的“并行仿真预演（Sim-in-the-Loop）+ 主动腕部视觉感知”长程具身操作闭环框架**

[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20Native%20%7C%20Docker%20Linux-0078D6)](#快速开始windows-原生--rtx-5070-12gb)
[![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX%205070%2012GB%20(Blackwell%20sm__120)-76B900)](#3-硬件显存效率与并行预演延迟加速比)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcu128%20(bf16)-EE4C2C)](#快速开始windows-原生--rtx-5070-12gb)
[![Physics](https://img.shields.io/badge/Simulator-MuJoCo%203.17%20%2B%20robosuite%201.5-10B981)](#系统闭环架构)

> **项目定位**：`ActiveSimLoop` 对标 *Post-GPT-Ada* 在线试错与主动纠偏范式，专门解决传统端到端模仿学习（Diffusion Policy）与开环 VLM 规划在面对 **100% 第三人称视角遮挡、未知大倾角微扰（$22^\circ\sim 45^\circ$ + 空中侧向冲量）及尺寸/摩擦 OOD 偏移** 时成功率骤降且无法自主恢复的痛点。在 **480 轮未见测试集** 上，本系统将 OOD 平均成功率从端到端 Diffusion Policy 的 **`21.2%`**（开环规划 **`15.0%`**）大幅提升至 **`77.5%`**（大倾角工况达 **`80.0%`**），同时通过零显存无头多进程并行仿真预演（`5.93x` 加速）将真实物理环境失败尝试削减 **`55.1%`**。

<p align="center">
  <img src="results/compare_ood_demo.gif" alt="ActiveSimLoop vs Baseline-IL 左右分屏 OOD 实战对比" width="96%"/>
</p>
<p align="center">
  <em>左屏：端到端模仿学习（<code>Baseline-IL</code> Diffusion Policy）在 100% 遮挡与大倾角冲量扰动下盲抓失败、物体倾倒。<br/>
  右屏：<b>ActiveSimLoop (Ours Full)</b> 自主移动腕部相机绕障立体观测，经 K=16 无头并行物理预演淘汰倾倒候选，完成空中 SO(3) 测地线扶正并稳稳立正放置。（完整 1080p 视频见 <code>results/compare_ood_demo_1080p.mp4</code>）</em>
</p>

---

## 核心技术亮点

1. **主动眼在手（Eye-in-Hand）立体感知与闭环自愈（`perception/`）**
   - 100% 基于双相机 RGB-D 像素与夹爪本体开度进行遮挡检测、滑脱监测与 6D 位姿估计（**零特权访问 MuJoCo 物体真值**）。
   - 基于标定 Franka Panda 手眼外参 $T_{\text{eef}\to\text{cam}}$ 与第 6 关节非对称限位约束规划安全绕障双目视点，在主视角被完全遮死时融合 `17,406+` 个三维点云，实现 **`1.71 mm`** 三维定位误差与 **`1.89°`** 倾角估计精度。
2. **零显存 `Sim-in-the-Loop` 并行物理预演筛选器（`sim_verifier/`）**
   - 基于 `mj_getState / mj_setState` 与控制器雅可比同步实现比特级物理状态快照（20 步闭环重放误差 **`0.00e+00`**），并同步至关闭渲染的常驻多进程无头 MuJoCo 副本池（`has_offscreen_renderer=False`，**0 MB GPU 显存占用**）。
   - 每个预演副本独立注入 **$\pm 15\%$ 摩擦/质量域随机化** 并解耦未来外力随机种子（严防因果泄露），仅需 **`2.19 s`** 即可完成 $K=16$ 组长程抓取-扶正-放置物理预演（相对串行加速 **`5.93x`**），提前剪枝 **`57.1% ~ 58.5%`** 的高风险/倾倒候选，使 `OOD-Tilt` 真实物理失败尝试削减 **`55.1%`**。
3. **机器人科班 `OSC_POSE` 柔顺控制与公平 `bf16` Diffusion Policy 基线（`controllers/`, `baselines/`）**
   - 基于操作空间阻抗控制构建防碰撞倾斜对齐抓取、空中 $SO(3)$ 测地线扶正与刚体力臂补偿（$\Delta p = R_{\text{up}} d_{\text{local}}$）精准放置原语。
   - 在单张 RTX 5070 (12GB) 上从零实现双相机 Spatial-Softmax + FiLM 1D-UNet **Diffusion Policy**（`bf16` 混合精度 + 10 步 DDIM），训练峰值保留显存仅 **`566.0 MB`**（远低于 6GB 安全红线）。

---

## 系统闭环架构

```mermaid
flowchart LR
    OBS["双相机 RGB-D + 本体状态<br/>(agentview & eye_in_hand)"] --> MON["VisualStateMonitor<br/>(遮挡检测 / 3D 点云融合<br/>RANSAC+PCA 位姿 / 滑脱监测)"]
    MON -->|"主视角遮挡 / 置信度低"| ACT["ActiveViewPlanner<br/>(腕部相机绕障双目探索)"]
    ACT -->|"融合多视角 RGB-D 点云"| MON
    MON -->|"PerceivedState"| VLM["System 2 高层规划器<br/>(云端 VLM API / 本地 Mock)"]
    VLM -->|"名义操作技能参数"| SIM["RolloutVerifier (Sim-in-the-Loop)<br/>K=16 无头多进程物理预演<br/>(+/-15% 摩擦与质量域随机化)"]
    SIM -->|"最优无碰撞/无倾倒参数"| OSC["OSC_POSE 柔顺技能原语<br/>(倾斜对齐抓取 + 手内 SO(3) 扶正<br/>+ 力臂补偿精准放置)"]
    OSC -->|"释放后重力静置检查"| CHK{"视觉确认已直立<br/>停稳于底座?"}
    CHK -->|"是"| DONE["任务完成"]
    CHK -->|"检测到倾倒 / 滑脱"| REC["闭环自愈 RECOVER<br/>(重新观测并扶正 / 重抓)"]
    REC --> MON
```

---

## 480 轮真实物理仿真定量消融结果

以下全部指标均由 `eval/run_benchmark.py --episodes 40 --workers 8` 在 **480 轮未见随机种子**（4 组方法 × 3 种工况 × 40 Episodes，种子 `50000+`，与 `ID-Clean` 训练集 `10000..10059` 严格隔离）上真实跑出并落盘至 `results/benchmark_results.json` 与 `results/benchmark_results.csv`（测试平台：Windows 11 原生 + NVIDIA GeForce RTX 5070 12GB `sm_120`，CUDA 12.8）。

<p align="center">
  <img src="results/ablation_summary_chart.png" alt="ActiveSimLoop 480 轮全量消融与并行加速汇总图" width="98%"/>
</p>

### 1. 端到端任务成功率（Success Rate %）与 OOD 泛化能力对比

| 消融方案 | 腕部主动感知 | 并行仿真预演 ($K=16$) | `ID-Clean` 成功率 | `OOD-Tilt` 成功率 | `OOD-Occluded` 成功率 | **OOD 平均成功率** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline-IL` (Diffusion Policy, `bf16`) | 无 | 无 | 97.5% (39/40) | 20.0% (8/40) | 22.5% (9/40) | 21.2% |
| `Baseline-OpenLoop` (单视角开环 `OSC_POSE`) | 无 | 无 | 100.0% (40/40) | 15.0% (6/40) | 15.0% (6/40) | 15.0% |
| `Ours (w/o SimVerify)` | **有** | 无 | 100.0% (40/40) | 55.0% (22/40) | 67.5% (27/40) | 61.2% |
| **`Ours (Full: ActiveSimLoop)`** | **有** | **有** | **100.0%** (40/40) | **80.0%** (32/40) | **75.0%** (30/40) | **77.5%** |

### 2. 异常自愈率、真实失败尝试削减率与末端放置精度

| 评测工况 | 方法 | 异常自愈率 (%) | 主动观测触发率 (%) | 真实失败尝试次数 | 真实无效尝试削减率 (%) | 虚拟预演剪枝比例 (%) | 平均最终中心误差 (cm) | 平均最终倾角 (deg) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OOD-Tilt` | `Baseline-IL` | 20.0% | 0.0% | 32 | — | — | 8.11 | 70.1° |
| `OOD-Tilt` | `Baseline-OpenLoop` | 15.0% | 0.0% | 34 | — | — | 7.76 | 77.8° |
| `OOD-Tilt` | `Ours (w/o SimVerify)` | 55.0% | 0.0% | 69 | — | — | 7.17 | 38.9° |
| `OOD-Tilt` | **`Ours (Full)`** | **80.0%** | 0.0% | **31** | **55.1%** (69 → 31) | **58.5%** (590/1008) | **4.85** | **15.9°** |
| `OOD-Occluded` | `Baseline-IL` | 22.5% | 0.0% | 31 | — | — | 12.43 | 59.0° |
| `OOD-Occluded` | `Baseline-OpenLoop` | 15.0% | 0.0% | 34 | — | — | 13.05 | 57.8° |
| `OOD-Occluded` | `Ours (w/o SimVerify)` | 67.5% | 100.0% | 43 | — | — | 5.33 | 20.7° |
| `OOD-Occluded` | **`Ours (Full)`** | **75.0%** | 100.0% | **31** | **27.9%** (43 → 31) | **57.1%** (548/960) | **3.45** | **9.7°** |

### 3. 硬件显存效率与并行预演延迟加速比

| 模块 / 预演并行配置 | 进程数 | 相机渲染 | GPU 显存占用 | 总耗时 (ms) | 单步 / 单候选均摊 (ms) | 相对串行加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline-IL` 训练（120 Epochs, `batch=64`, `bf16`） | — | 离线 `128×128` HDF5 | **566.0 MB**（峰值保留） | — | — | — |
| `Baseline-IL` 推理（10 步 DDIM 动作块） | — | 双路 `128×128` RGB | `< 480 MB` | `51.44 ~ 76.87 ms/chunk` | `6.43 ~ 9.61 ms/step` | — |
| `Sim-in-the-Loop Serial (W=1)` | 1 | 关闭（无头纯物理） | **0 MB** | `12973.74 ms` ($K=16$) | `810.86 ms/cand` | `1.00x` |
| `Sim-in-the-Loop Parallel (W=4)` | 4 | 关闭（无头纯物理） | **0 MB** | `3400.86 ms` ($K=16$) | `212.55 ms/cand` | **`3.81x`** |
| **`Sim-in-the-Loop Parallel (W=8)`** | **8** | **关闭（无头纯物理）** | **0 MB** | **`2188.71 ms`** ($K=16$) | **`136.79 ms/cand`** | **`5.93x`** |
| `Sim-in-the-Loop Parallel (W=12)` | 12 | 关闭（无头纯物理） | **0 MB** | `2252.34 ms` ($K=16$) | `140.77 ms/cand` | **`5.76x`** |

<p align="center">
  <img src="results/phase3/phase3_active_perception_walkthrough.png" alt="腕部相机主动绕障立体感知全流程" width="48%"/>
  <img src="results/phase4/phase4_k16_and_speedup.png" alt="K=16 候选物理评分剪枝与多进程并行加速" width="49%"/>
</p>

---

## 工程目录结构

```text
ActiveSimLoop/
├── configs/
│   ├── default.yaml               # 任务、控制器、OOD 工况、VLM 与并行预演超参配置
│   └── pip_constraints.txt        # RTX 5070 (cu128) PyTorch 版本锁，防止依赖降级
├── envs/
│   ├── win_platform.py            # Windows 中文路径 VFS 虚拟挂载、EGL/WGL 与 MuJoCo 3.17 桥接
│   ├── tilt_recover_env.py        # 自定义 robosuite 双相机倾斜/遮挡/冲量扰动环境
│   └── state_sync.py              # 比特级 mj_getState/mj_setState 快照同步与域随机化
├── controllers/
│   └── skill_primitives.py        # 世界系 OSC_POSE 技能原语（倾斜抓取、SO(3) 扶正、精准放置）
├── perception/
│   ├── state_monitor.py           # 分辨率无关遮挡检测、3D RGB-D RANSAC/PCA 位姿与滑脱监测
│   └── active_view.py             # 基于手眼标定的腕部相机主动双目探索视点规划器
├── planner/
│   ├── vlm_client.py              # 统一 VLM 客户端（兼容 OpenAI SDK 云端 API + 零费用 Mock）
│   └── closed_loop_agent.py       # 闭环状态机：OBSERVE -> ACTIVE_PERCEPTION -> PLAN -> SIM_VERIFY -> EXECUTE -> RECOVER
├── sim_verifier/
│   └── rollout_verifier.py        # 常驻多进程无头 K=16 并行物理预演与打分筛选器
├── baselines/
│   ├── collect_demos.py           # 确定性节拍专家轨迹采集脚本（HDF5）
│   └── il_policy.py               # bf16 双相机 Spatial-Softmax + FiLM 1D-UNet Diffusion Policy
├── eval/
│   ├── run_benchmark.py           # 480 轮（3 工况 × 4 方案 × 40 轮）全量定量消融评测脚本
│   ├── record_compare.py          # 1080p 左右分屏 MP4 与双通调色板优化 GIF 录制器
│   └── verify_phase0..6.py        # 各阶段自动化回归与数据一致性审计脚本
├── docker/
│   └── Dockerfile                 # CUDA 12.8 + Headless EGL 跨平台复现镜像
├── docs/
│   ├── ros2_architecture.md       # ROS 2 真机节点化架构与数字孪生迁移指南（中文）
│   └── resume_and_interview_guide.md # 中英文 STAR 简历包装与 10 大面试深挖 QA 手册
├── results/                       # 真实落盘 JSON/CSV 指标、三联科研图、1080p MP4 与 README GIF
├── README.md                      # 英文版开源主页
└── README_ZH.md                   # 中文版开源主页（当前文档）
```

---

## 快速开始（Windows 原生 + RTX 5070 12GB）

### 1. 创建环境与安装 `cu128` 依赖

```powershell
# 1. 创建 Python 3.10 环境
conda create -n embodied python=3.10 -y
conda activate embodied

# 2. 优先安装 CUDA 12.8 (cu128) PyTorch（RTX 5070 Blackwell sm_120 必需）
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128

# 3. 锁定约束安装 MuJoCo、robosuite 与视觉依赖（防止覆写 cu128 PyTorch）
pip install -r requirements.txt -c configs/pip_constraints.txt
```

### 2. 可选：接入真实云端 VLM API（默认零费用本地 `mock` 模式）

如需将 `VLMPlannerClient` 从本地 `mock` 模式（0 显存、0 API 费用）切换至真实云端多模态大模型（如 Qwen-VL-Max / GPT-4o / Gemini）：

```powershell
Copy-Item .env.example .env
# 在 .env 中填入 VLM_API_KEY / VLM_BASE_URL / VLM_MODEL，并将 configs/default.yaml 的 vlm.mode 改为 "api"
```

### 3. 一键复现全流程

```powershell
# 1. 验证 RTX 5070 bf16、双相机渲染及 0.00e+00 状态快照精度
python eval/verify_phase0.py
python eval/verify_phase1.py

# 2. 采集 60 条 ID-Clean 专家轨迹并训练 bf16 Diffusion Policy（峰值显存 < 0.6 GB）
python baselines/collect_demos.py --episodes 60
python eval/verify_phase2.py --epochs 120 --episodes 30

# 3. 运行 480 轮全量消融评测与并行加速比基准测试
python eval/run_benchmark.py --episodes 40 --workers 8

# 4. 录制 1080p 左右分屏对比视频（MP4）与高清 README GIF
python eval/record_compare.py --occluded-seed 52001 --tilt-seed 51001 --workers 8
```

### 4. Linux / 云端 GPU Docker 一键复现

```bash
docker build -f docker/Dockerfile -t activesimloop:cu128 .
docker run --gpus all -v $(pwd)/results:/workspace/ActiveSimLoop/results activesimloop:cu128 \
    python eval/run_benchmark.py --episodes 40 --workers 8
```

---

## 更多中文文档

* **ROS 2 真机节点化部署架构**：[`docs/ros2_architecture.md`](docs/ros2_architecture.md)
* **中英文 STAR 简历描述与面试深挖 QA 手册**：[`docs/resume_and_interview_guide.md`](docs/resume_and_interview_guide.md)
