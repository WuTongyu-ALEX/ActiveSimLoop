# ActiveSimLoop

<p align="center">
  <b>English</b> | <a href="README_ZH.md">简体中文</a>
</p>

**Parallel Sim-in-the-Loop Verification + Active Wrist-Camera Perception for Long-Horizon Robotic Manipulation under OOD Perturbations & Visual Occlusion**

[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20Native%20%7C%20Docker%20Linux-0078D6)](#quick-start-windows-native--rtx-5070-12gb)
[![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX%205070%2012GB%20(Blackwell%20sm__120)-76B900)](#hardware--vram-efficiency)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcu128%20(bf16)-EE4C2C)](#quick-start-windows-native--rtx-5070-12gb)
[![Physics](https://img.shields.io/badge/Simulator-MuJoCo%203.17%20%2B%20robosuite%201.5-10B981)](#system-architecture)

> **定位（中文简介）**：`ActiveSimLoop` 是一个面向分布外（OOD）未知倾角微扰、尺寸/摩擦偏移与第三人称视觉完全遮挡的长程具身操作闭环框架（对标 *Post-GPT-Ada* 在线试错与主动纠偏范式）。系统结合 **腕部相机主动绕障立体感知（Active Eye-in-Hand Stereo Perception）**、**无头多进程并行物理预演筛选（$K=16$ Headless Sim-in-the-Loop Verification，0 MB 显存开销，`5.93x` 并行加速）** 与 **操作空间柔顺阻抗控制（`OSC_POSE` + 手内 $SO(3)$ 测地线扶正）**，在 **480 轮未见测试集** 上将 OOD 平均成功率从端到端 Diffusion Policy 的 **`21.2%`**（开环规划 **`15.0%`**）大幅提升至 **`77.5%`**（其中大倾角扰动工况达 **`80.0%`**，真实物理失败尝试削减 **`55.1%`**）。

<p align="center">
  <img src="results/compare_ood_demo.gif" alt="ActiveSimLoop vs Baseline-IL Split-Screen OOD Comparison" width="96%"/>
</p>
<p align="center">
  <em>Left: End-to-End Diffusion Policy (<code>Baseline-IL</code>) fails under 100% 3rd-person occlusion and steep tilt + mid-lift impulse.<br/>
  Right: <b>ActiveSimLoop (Ours Full)</b> autonomously sweeps its wrist camera around the occluder, prunes toppling candidates via K=16 headless physics rollouts, uprights in-hand on SO(3), and places upright on the coaster. (Full 1080p MP4: <code>results/compare_ood_demo_1080p.mp4</code>)</em>
</p>

---

## Core Highlights

1. **Active Eye-in-Hand Perception & Closed-Loop Self-Healing (`perception/`)**
   - Detects 3rd-person `agentview` occlusion and tilt/slip anomalies purely from dual RGB-D sensors + gripper proprioception (**zero privileged MuJoCo object ground-truth access**).
   - Plans joint-limit-safe stereo viewpoints using the calibrated Franka Panda Hand-Eye transform $T_{\text{eef}\to\text{cam}}$, fusing `17,406+` 3D surface points behind a 100% blocked main camera to achieve **`1.71 mm`** 3D position error and **`1.89°`** tilt estimation accuracy.
2. **0-VRAM Parallel `Sim-in-the-Loop` Physics Verification (`sim_verifier/`)**
   - Synchronizes live physical & controller snapshots (`mj_getState` / `mj_setState` with **`0.00e+00`** 20-step replay discrepancy) to persistent headless pure-physics worker processes (`has_offscreen_renderer=False`).
   - Injects **$\pm 15\%$ friction and mass domain randomization** with decoupled disturbance RNGs (preventing causal leakage) to score $K=16$ candidate grasp/reorientation tuples in **`2.19 s`** (`5.93x` speedup over serial), pruning **`57.1% ~ 58.5%`** of colliding/slipping rollouts before physical execution and slashing real-world failed attempts by **`55.1%`** on `OOD-Tilt`.
3. **Compliant `OSC_POSE` Manipulation & Fair `bf16` Diffusion Policy Baseline (`controllers/`, `baselines/`)**
   - Implements parameterized $SE(3)$ compliant primitives including prop-clearing aligned grasping, mid-air $SO(3)$ geodesic uprighting with rigid lever-arm compensation $\Delta p = R_{\text{up}} d_{\text{local}}$, and gentle coaster touchdown.
   - Includes a clean Vision-Conditioned **Diffusion Policy** baseline (Dual-Camera GroupNorm CNN + Spatial-Softmax + FiLM 1D-UNet + 10-step DDIM) trained in `bf16` on RTX 5070 12GB with only **`566.0 MB`** peak reserved VRAM.

---

## System Architecture

```mermaid
flowchart LR
    OBS["Dual RGB-D + Proprio<br/>(agentview & eye_in_hand)"] --> MON["VisualStateMonitor<br/>(Occlusion, 3D PointCloud<br/>RANSAC/PCA Pose & Slip)"]
    MON -->|"Occluded / Uncertain"| ACT["ActiveViewPlanner<br/>(Wrist Stereo NBV Sweep)"]
    ACT -->|"Fused Multi-View RGB-D"| MON
    MON -->|"PerceivedState"| VLM["System 2 Planner<br/>(Cloud VLM API / Local Mock)"]
    VLM -->|"Nominal Skill Params"| SIM["RolloutVerifier (Sim-in-the-Loop)<br/>K=16 Headless Physics Workers<br/>(+/-15% Friction & Mass Rand.)"]
    SIM -->|"Optimal Collision-Free Action"| OSC["OSC_POSE Skill Primitives<br/>(Aligned Grasp + In-Hand SO(3)<br/>Uprighting + Precision Place)"]
    OSC -->|"Post-Place Gravity Settle"| CHK{"Visually Upright<br/>on Coaster?"}
    CHK -->|"Yes"| DONE["Task Complete"]
    CHK -->|"Tilt / Slip Anomaly"| REC["Closed-Loop RECOVER<br/>(Re-Observe & Re-Grasp / Nudge)"]
    REC --> MON
```

---

## Quantitative Benchmark Results (480 Real Physics Episodes)

All metrics below are generated directly by `eval/run_benchmark.py --episodes 40 --workers 8` across **480 unseen simulation episodes** (`4` methods × `3` test suites × `40` unseen seeds `50000+`, zero overlap with training demos `10000..10059`) on **Windows 11 + NVIDIA GeForce RTX 5070 (12GB, `sm_120`, CUDA 12.8)** and saved in `results/benchmark_results.json` & `results/benchmark_results.csv`.

<p align="center">
  <img src="results/ablation_summary_chart.png" alt="ActiveSimLoop 480-Episode Ablation & Parallel Speedup Summary" width="98%"/>
</p>

### 1. End-to-End Task Success Rate & OOD Generalization (`40` Unseen Episodes / Suite)

| Ablation Method | Active Wrist View | Sim-in-the-Loop ($K=16$) | `ID-Clean` SR (%) | `OOD-Tilt` SR (%) | `OOD-Occluded` SR (%) | **OOD Mean SR (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline-IL` (Diffusion Policy, `bf16`) | No | No | 97.5% (39/40) | 20.0% (8/40) | 22.5% (9/40) | 21.2% |
| `Baseline-OpenLoop` (Single-View `OSC_POSE`) | No | No | 100.0% (40/40) | 15.0% (6/40) | 15.0% (6/40) | 15.0% |
| `Ours (w/o SimVerify)` | Yes | No | 100.0% (40/40) | 55.0% (22/40) | 67.5% (27/40) | 61.2% |
| **`Ours (Full: ActiveSimLoop)`** | **Yes** | **Yes** | **100.0%** (40/40) | **80.0%** (32/40) | **75.0%** (30/40) | **77.5%** |

### 2. Anomaly Self-Healing, Physical Trial-and-Error Reduction & Placement Precision

| Test Suite | Method | Anomaly Recovery (%) | Active View Trigger (%) | Failed Physical Attempts | Invalid Attempt Reduction (%) | Virtual Candidates Pruned (%) | Mean Final XY Err (cm) | Mean Final Tilt (deg) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OOD-Tilt` | `Baseline-IL` | 20.0% | 0.0% | 32 | — | — | 8.11 | 70.1° |
| `OOD-Tilt` | `Baseline-OpenLoop` | 15.0% | 0.0% | 34 | — | — | 7.76 | 77.8° |
| `OOD-Tilt` | `Ours (w/o SimVerify)` | 55.0% | 0.0% | 69 | — | — | 7.17 | 38.9° |
| `OOD-Tilt` | **`Ours (Full)`** | **80.0%** | 0.0% | **31** | **55.1%** (69 → 31) | **58.5%** (590/1008) | **4.85** | **15.9°** |
| `OOD-Occluded` | `Baseline-IL` | 22.5% | 0.0% | 31 | — | — | 12.43 | 59.0° |
| `OOD-Occluded` | `Baseline-OpenLoop` | 15.0% | 0.0% | 34 | — | — | 13.05 | 57.8° |
| `OOD-Occluded` | `Ours (w/o SimVerify)` | 67.5% | 100.0% | 43 | — | — | 5.33 | 20.7° |
| `OOD-Occluded` | **`Ours (Full)`** | **75.0%** | **100.0%** | **31** | **27.9%** (43 → 31) | **57.1%** (548/960) | **3.45** | **9.7°** |

### 3. Hardware & VRAM Efficiency / Parallel Rollout Latency

| Module / Verifier Configuration | Workers | Camera Rendering | GPU VRAM Usage | Total Latency (ms) | Per-Step / Candidate (ms) | Speedup vs Serial |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline-IL` Training (120 Epochs, `batch=64`, `bf16`) | — | Cached `128×128` HDF5 | **566.0 MB** (Peak Reserved) | — | — | — |
| `Baseline-IL` Inference (10-Step DDIM Action Chunk) | — | Dual `128×128` RGB | `< 480 MB` | `51.44 ~ 76.87 ms/chunk` | `6.43 ~ 9.61 ms/step` | — |
| `Sim-in-the-Loop Serial (W=1)` | 1 | Disabled (Headless) | **0 MB** | `12973.74 ms` ($K=16$) | `810.86 ms/cand` | `1.00x` |
| `Sim-in-the-Loop Parallel (W=4)` | 4 | Disabled (Headless) | **0 MB** | `3400.86 ms` ($K=16$) | `212.55 ms/cand` | **`3.81x`** |
| **`Sim-in-the-Loop Parallel (W=8)`** | **8** | **Disabled (Headless)** | **0 MB** | **`2188.71 ms`** ($K=16$) | **`136.79 ms/cand`** | **`5.93x`** |
| `Sim-in-the-Loop Parallel (W=12)` | 12 | Disabled (Headless) | **0 MB** | `2252.34 ms` ($K=16$) | `140.77 ms/cand` | **`5.76x`** |

<p align="center">
  <img src="results/phase3/phase3_active_perception_walkthrough.png" alt="Active Wrist Stereo Perception Walkthrough" width="48%"/>
  <img src="results/phase4/phase4_k16_and_speedup.png" alt="K=16 Candidate Pruning & Parallel Speedup" width="49%"/>
</p>

---

## Repository Structure

```text
ActiveSimLoop/
├── configs/
│   ├── default.yaml               # Task, OSC_POSE, OOD suites, VLM & SimVerify hyperparameters
│   └── pip_constraints.txt        # Strict CUDA 12.8 (cu128) PyTorch version lock for RTX 5070
├── envs/
│   ├── win_platform.py            # Windows C++/OpenGL/NVRTC non-ASCII VFS & MuJoCo 3.17 bridge
│   ├── tilt_recover_env.py        # Custom robosuite dual-camera OOD tilt/occlusion/impulse env
│   └── state_sync.py              # Bit-exact mj_getState/mj_setState snapshot & domain randomization
├── controllers/
│   └── skill_primitives.py        # World-frame OSC_POSE skills (aligned grasp, SO(3) upright, nudge, place)
├── perception/
│   ├── state_monitor.py           # Resolution-invariant occlusion, 3D RGB-D RANSAC/PCA pose & slip monitor
│   └── active_view.py             # Hand-Eye calibrated Eye-in-Hand stereo viewpoint planner
├── planner/
│   ├── vlm_client.py              # OpenAI-compatible VLM client (.env cloud API + 0-cost Mock mode)
│   └── closed_loop_agent.py       # OBSERVE -> ACTIVE_PERCEPTION -> PLAN -> SIM_VERIFY -> EXECUTE -> RECOVER
├── sim_verifier/
│   └── rollout_verifier.py        # Persistent multi-process headless K=16 physics rollout verifier
├── baselines/
│   ├── collect_demos.py           # Deterministic-cadence expert demonstration collector (HDF5)
│   └── il_policy.py               # bf16 Dual-Camera Spatial-Softmax + FiLM 1D-UNet Diffusion Policy
├── eval/
│   ├── run_benchmark.py           # Full 480-episode (3 suites x 4 methods) quantitative ablation script
│   ├── record_compare.py          # 1080p split-screen MP4 & 2-pass palette-optimized GIF recorder
│   └── verify_phase0..6.py        # Automated per-phase regression & integrity test suite
├── docker/
│   └── Dockerfile                 # Reproducible CUDA 12.8 + Headless EGL container
├── docs/
│   ├── ros2_architecture.md       # ROS 2 Humble/Jazzy real-robot Franka Research 3 deployment design
│   └── resume_and_interview_guide.md # Bilingual STAR resume descriptions & technical interview Q&A
├── results/                       # Measured JSON/CSV tables, charts, 1080p MP4 & README GIF
└── README.md
```

---

## Quick Start (Windows Native + RTX 5070 12GB)

### 1. Environment Setup (Conda / Miniforge + PyTorch `cu128`)

```powershell
# 1. Create Python 3.10 environment
conda create -n embodied python=3.10 -y
conda activate embodied

# 2. Install CUDA 12.8 PyTorch FIRST (mandatory for NVIDIA RTX 5070 Blackwell sm_120)
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128

# 3. Install MuJoCo, robosuite & vision stack under strict cu128 constraints
pip install -r requirements.txt -c configs/pip_constraints.txt
```

### 2. Optional Cloud VLM API Configuration (Defaults to Zero-Cost `mock` Mode)

Copy `.env.example` to `.env` if you wish to switch `VLMPlannerClient` from local deterministic `mock` mode (`0 MB` VRAM, `0` API cost) to a live cloud multimodal VLM (`Qwen-VL-Max`, `GPT-4o`, or `Gemini`):

```powershell
Copy-Item .env.example .env
# Edit VLM_API_KEY / VLM_BASE_URL / VLM_MODEL in .env and set vlm.mode: "api"
```

### 3. End-to-End Reproduction Pipeline

```powershell
# Step 1: Verify RTX 5070 sm_120 bf16 Tensor Cores, dual-camera rendering & 0.00e+00 snapshot sync
python eval/verify_phase0.py
python eval/verify_phase1.py

# Step 2: Collect 60 ID-Clean expert demos & train bf16 Diffusion Policy (< 0.6 GB VRAM)
python baselines/collect_demos.py --episodes 60
python eval/verify_phase2.py --epochs 120 --episodes 30

# Step 3: Run full 480-episode (4 methods x 3 suites x 40 episodes) ablation & parallel speedup benchmark
python eval/run_benchmark.py --episodes 40 --workers 8

# Step 4: Render 1080p split-screen comparison video (MP4) and README GIF
python eval/record_compare.py --occluded-seed 52001 --tilt-seed 51001 --workers 8
```

### 4. Reproducible Docker Execution (Linux / CI Cloud GPUs)

```bash
docker build -f docker/Dockerfile -t activesimloop:cu128 .
docker run --gpus all -v $(pwd)/results:/workspace/ActiveSimLoop/results activesimloop:cu128 \
    python eval/run_benchmark.py --episodes 40 --workers 8
```

---

## Real-Robot ROS 2 Deployment Guide

See **[`docs/ros2_architecture.md`](docs/ros2_architecture.md)** for the full multi-rate ROS 2 Humble/Jazzy node topology (`state_monitor_node`, `active_view_node`, `rollout_verifier_node`, `osc_skill_action_server`, and 1000 Hz `franka_ros2` `CartesianImpedanceController`) and Real-to-Sim Digital Twin proxy synchronization protocol.
