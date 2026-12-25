# ActiveSimLoop Full Quantitative Ablation Benchmark (40 Unseen Episodes / Suite)

- **Total Real Physics Episodes Evaluated**: `480` (`4` methods × `3` test suites × `40` unseen seeds `50000+`)
- **Hardware**: Windows Native + NVIDIA GeForce RTX 5070 (12GB VRAM, `sm_120`, PyTorch `cu128`)

## 1. End-to-End Task Success Rate & OOD Generalization

| Method | Active Wrist View | Sim-in-the-Loop ($K=16$) | `ID-Clean` SR (%) | `OOD-Tilt` SR (%) | `OOD-Occluded` SR (%) | **OOD Mean SR (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline-IL | No | No | 97.5% (39/40) | 20.0% (8/40) | 22.5% (9/40) | 21.2% |
| Baseline-OpenLoop | No | No | 100.0% (40/40) | 15.0% (6/40) | 15.0% (6/40) | 15.0% |
| Ours (w/o SimVerify) | Yes | No | 100.0% (40/40) | 55.0% (22/40) | 67.5% (27/40) | 61.2% |
| **Ours (Full)** | **Yes** | **Yes** | 100.0% (40/40) | **80.0%** (32/40) | **75.0%** (30/40) | **77.5%** |

## 2. Anomaly Self-Healing, Invalid Attempt Reduction & Per-Suite Telemetry

| Suite | Method | Success Rate (%) | Anomaly Recovery (%) | Active View Trigger (%) | Failed Physical Attempts | Invalid Attempt Reduction (%) | Virtual Cand. Pruned (%) | Final XY Err (cm) | Final Tilt (deg) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ID-Clean` | `Baseline-IL` | 97.5% | 97.5% | 0.0% | 1 | — | — | 1.49 | 0.1 |
| `ID-Clean` | `Baseline-OpenLoop` | 100.0% | 100.0% | 0.0% | 0 | — | — | 0.42 | 0.0 |
| `ID-Clean` | `Ours (w/o SimVerify)` | 100.0% | 100.0% | 0.0% | 0 | — | — | 0.13 | 0.0 |
| `ID-Clean` | `Ours (Full)` | 100.0% | 100.0% | 0.0% | 0 | 0.0% | 0.0% (0/640) | 0.05 | 0.0 |
| `OOD-Tilt` | `Baseline-IL` | 20.0% | 20.0% | 0.0% | 32 | — | — | 8.11 | 70.1 |
| `OOD-Tilt` | `Baseline-OpenLoop` | 15.0% | 15.0% | 0.0% | 34 | — | — | 7.76 | 77.8 |
| `OOD-Tilt` | `Ours (w/o SimVerify)` | 55.0% | 55.0% | 0.0% | 69 | — | — | 7.17 | 38.9 |
| `OOD-Tilt` | `Ours (Full)` | 80.0% | 80.0% | 0.0% | 31 | **55.1%** | 58.5% (590/1008) | 4.85 | 15.9 |
| `OOD-Occluded` | `Baseline-IL` | 22.5% | 22.5% | 0.0% | 31 | — | — | 12.43 | 59.0 |
| `OOD-Occluded` | `Baseline-OpenLoop` | 15.0% | 15.0% | 0.0% | 34 | — | — | 13.05 | 57.8 |
| `OOD-Occluded` | `Ours (w/o SimVerify)` | 67.5% | 67.5% | 100.0% | 43 | — | — | 5.33 | 20.7 |
| `OOD-Occluded` | `Ours (Full)` | 75.0% | 75.0% | 100.0% | 31 | **27.9%** | 57.1% (548/960) | 3.45 | 9.7 |

## 3. Planning, Policy Inference & Sim-in-the-Loop Parallel Speedup Latency

| Execution / Verifier Mode | Workers | Render Mode | GPU VRAM | $K=16$ Total Latency (ms) | Amortized / Candidate (ms) | Speedup vs Serial |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Serial (W=1)` | 1 | Pure Physics (Headless) | 0 MB | 12973.74 | 810.86 | **1.00x** |
| `Parallel (W=4)` | 4 | Pure Physics (Headless) | 0 MB | 3400.86 | 212.55 | **3.81x** |
| `Parallel (W=8)` | 8 | Pure Physics (Headless) | 0 MB | 2188.71 | 136.79 | **5.93x** |
| `Parallel (W=12)` | 12 | Pure Physics (Headless) | 0 MB | 2252.34 | 140.77 | **5.76x** |

- **`Baseline-IL` Diffusion Policy (10-step DDIM, `bf16` on RTX 5070)**: `76.87 ms` per 8-step action chunk (`9.61 ms/step` amortized).
- **System 2 Planner (`VLMPlannerClient` Mock / Rule Engine)**: `0.004 ms/call` (0 MB local VRAM; `.env` plug-and-play cloud OpenAI-compatible VLM API).
