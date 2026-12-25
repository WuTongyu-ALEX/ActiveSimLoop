"""
ActiveSimLoop Full Quantitative Ablation & Latency Benchmark (`eval/run_benchmark.py`).

Executes the complete 3 Suites x 4 Ablation Methods evaluation matrix on unseen test
episodes (default: 40 episodes per cell = 480 real physics episodes total) plus the
Serial vs Multi-Process Parallel Sim-in-the-Loop latency scaling benchmark:

Suites:
    1. `ID-Clean`     : Upright pillar, unoccluded, nominal geometry & friction.
    2. `OOD-Tilt`     : Steep initial lean (24~45 deg on support cylinder) + 0.24 N mid-lift impulse.
    3. `OOD-Occluded` : 100% blocked 3rd-person `agentview` + 22~42 deg tilt + +/-20% size shift
                        + 0.7~1.3x friction shift + 0.18 N mid-lift impulse.

Methods:
    1. `Baseline-IL`          : Dual-camera bf16 Diffusion Policy trained on 60 `ID-Clean` demos.
    2. `Baseline-OpenLoop`    : Single-shot `agentview` planning + OSC_POSE execution (no active view, no SimVerify).
    3. `Ours (w/o SimVerify)` : Active wrist-camera stereo perception + closed-loop recovery, without Sim-in-the-Loop.
    4. `Ours (Full)`          : Full closed-loop system (Active Wrist Perception + K=16 Parallel Sim-in-the-Loop + Recovery).

Outputs saved to `results/`:
    - `results/benchmark_results.json`
    - `results/benchmark_results.csv`
    - `results/latency_scaling.csv`
    - `results/benchmark_table.md`
    - `results/ablation_summary_chart.png`
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.win_platform import setup_windows_runtime

setup_windows_runtime()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines.il_policy import DiffusionPolicyAgent, DiffusionPolicyConfig
from controllers.skill_primitives import GraspPlanParams
from envs.tilt_recover_env import TiltRecoverPlaceEnv
from perception.state_monitor import VisualStateMonitor
from planner.closed_loop_agent import ClosedLoopAgent, EpisodeExecutionLog
from sim_verifier.rollout_verifier import RolloutVerifier

SUITES = ("ID-Clean", "OOD-Tilt", "OOD-Occluded")
METHODS = (
    "Baseline-IL",
    "Baseline-OpenLoop",
    "Ours (w/o SimVerify)",
    "Ours (Full)",
)


def run_baseline_il_eval(
    ckpt_path: Path,
    episodes_per_suite: int = 40,
    base_eval_seed: int = 50000,
    eval_horizon: int = 165,
) -> Dict[str, Dict]:
    cfg = DiffusionPolicyConfig(img_size=128, batch_size=64, use_bf16=True)
    il_agent = DiffusionPolicyAgent(cfg=cfg, device="cuda:0")
    il_agent.load(ckpt_path)

    env = TiltRecoverPlaceEnv(
        suite_name="ID-Clean",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        use_object_obs=True,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights=cfg.img_size,
        camera_widths=cfg.img_size,
        horizon=eval_horizon + 10,
        seed=base_eval_seed,
    )

    out: Dict[str, Dict] = {}
    for s_idx, suite_name in enumerate(SUITES):
        successes = 0
        anomaly_eps = 0
        recovered_eps = 0
        chunk_lats: List[float] = []
        xy_errs: List[float] = []
        tilts: List[float] = []
        steps_list: List[int] = []
        t0 = time.perf_counter()

        for ep in range(episodes_per_suite):
            ep_seed = base_eval_seed + s_idx * 1000 + ep
            obs = env.set_suite(suite_name, reset=True, seed=ep_seed)
            il_agent.reset_rollout()

            init_m = env.get_task_metrics()
            had_anom = bool(
                env.episode_params.get("occluder_enabled", False)
                or init_m["tilt_deg"] >= 10.0
                or float(env.episode_params.get("lateral_impulse", 0.0)) > 0.0
            )

            stable_ok = 0
            ep_ok = False
            steps_run = 0
            for _ in range(eval_horizon):
                action, infer_ms = il_agent.predict_action(obs)
                if infer_ms > 0.0:
                    chunk_lats.append(infer_ms)
                obs, _, _, info = env.step(action)
                steps_run += 1
                if info.get("success", False):
                    stable_ok += 1
                    if stable_ok >= 5:
                        ep_ok = True
                        break
                else:
                    stable_ok = 0

            m = env.get_task_metrics()
            is_succ = bool(ep_ok or m["success"])
            successes += int(is_succ)
            if had_anom:
                anomaly_eps += 1
                recovered_eps += int(is_succ)

            xy_errs.append(float(m["xy_dist_to_target"]))
            tilts.append(float(m["tilt_deg"]))
            steps_list.append(steps_run)

        sr_pct = round(100.0 * successes / max(1, episodes_per_suite), 2)
        rec_pct = round(100.0 * recovered_eps / max(1, anomaly_eps), 2) if anomaly_eps > 0 else sr_pct
        mean_chunk_ms = round(float(np.mean(chunk_lats)), 2) if chunk_lats else 0.0
        amortized_ms = round(mean_chunk_ms / cfg.exec_horizon, 2)

        out[suite_name] = {
            "method": "Baseline-IL",
            "suite": suite_name,
            "episodes": episodes_per_suite,
            "successes": successes,
            "success_rate_pct": sr_pct,
            "anomaly_episodes": anomaly_eps,
            "anomaly_recovery_rate_pct": rec_pct,
            "explicit_recover_triggered_episodes": 0,
            "explicit_recover_healed_pct": 0.0,
            "active_perception_trigger_rate_pct": 0.0,
            "total_grasp_attempts": episodes_per_suite,
            "total_failed_attempts": episodes_per_suite - successes,
            "invalid_attempt_reduction_vs_nosim_pct": 0.0,
            "sim_candidates_evaluated": 0,
            "sim_invalid_candidates_rejected": 0,
            "sim_candidate_rejection_rate_pct": 0.0,
            "plan_or_policy_latency_ms": amortized_ms,
            "ddim_chunk_latency_ms": mean_chunk_ms,
            "sim_verify_latency_ms": 0.0,
            "avg_env_steps": round(float(np.mean(steps_list)), 1),
            "avg_final_xy_err_m": round(float(np.mean(xy_errs)), 4),
            "avg_final_tilt_deg": round(float(np.mean(tilts)), 2),
            "wall_time_sec": round(time.perf_counter() - t0, 2),
        }
        print(
            f"[Baseline-IL          | {suite_name:12s}] "
            f"SR: {successes:2d}/{episodes_per_suite} ({sr_pct:5.1f}%) | "
            f"Recov: {rec_pct:5.1f}% | FailedAtt: {episodes_per_suite - successes:2d} | "
            f"PolicyLat: {amortized_ms:.2f} ms/step ({mean_chunk_ms:.1f} ms/chunk)"
        )

    env.close()
    return out


def run_closed_loop_eval(
    ablation_mode: str,
    episodes_per_suite: int = 40,
    base_eval_seed: int = 50000,
    num_workers: int = 8,
    nosim_ref: Dict[str, Dict] | None = None,
) -> Dict[str, Dict]:
    verifier = None
    if ablation_mode == "ours_full":
        verifier = RolloutVerifier(
            num_candidates=16,
            num_workers=num_workers,
            mode="parallel",
            friction_jitter=0.15,
            mass_jitter=0.15,
            seed=42,
        )

    env = TiltRecoverPlaceEnv(
        suite_name="ID-Clean",
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights=256,
        camera_widths=256,
        camera_depths=True,
        horizon=420,
        seed=base_eval_seed,
    )
    agent = ClosedLoopAgent(ablation_mode=ablation_mode, sim_verifier=verifier, seed=42)

    if verifier is not None:
        obs_w = env.set_suite("OOD-Tilt", reset=True, seed=51000)
        st_w = agent.monitor.observe(env, obs_w, use_wrist_cam=True)
        verifier.verify_and_select(
            env,
            GraspPlanParams(
                est_pillar_pos=st_w.est_pillar_pos.copy(),
                est_tilt_deg=st_w.est_tilt_deg,
                est_azimuth_rad=st_w.est_azimuth_rad,
            ),
            st_w,
        )

    out: Dict[str, Dict] = {}
    for s_idx, suite_name in enumerate(SUITES):
        logs: List[EpisodeExecutionLog] = []
        t0 = time.perf_counter()

        for ep in range(episodes_per_suite):
            ep_seed = base_eval_seed + s_idx * 1000 + ep
            obs = env.set_suite(suite_name, reset=True, seed=ep_seed)
            logs.append(agent.run_episode(env, obs))

        n_ep = len(logs)
        n_succ = sum(int(x.success) for x in logs)
        sr_pct = round(100.0 * n_succ / max(1, n_ep), 2)

        anom_eps = [x for x in logs if x.had_anomaly]
        rec_eps = [x for x in anom_eps if x.recovered_from_anomaly]
        rec_pct = round(100.0 * len(rec_eps) / len(anom_eps), 2) if anom_eps else sr_pct

        trig_rec = [x for x in logs if x.recovery_triggers > 0]
        healed_rec = [x for x in trig_rec if x.success]
        healed_pct = round(100.0 * len(healed_rec) / len(trig_rec), 2) if trig_rec else 0.0

        active_pct = round(100.0 * sum(int(x.active_perception_triggered) for x in logs) / max(1, n_ep), 2)
        total_att = sum(x.grasp_attempts for x in logs)
        failed_att = sum(x.failed_grasp_or_place_attempts for x in logs)

        total_cands = sum(x.sim_candidates_evaluated for x in logs)
        rej_cands = sum(x.sim_invalid_candidates_rejected for x in logs)
        cand_rej_pct = round(100.0 * rej_cands / max(1, total_cands), 2) if total_cands > 0 else 0.0

        invalid_red_pct = 0.0
        if ablation_mode == "ours_full" and nosim_ref and suite_name in nosim_ref:
            base_fail = int(nosim_ref[suite_name]["total_failed_attempts"])
            if base_fail > 0:
                invalid_red_pct = round(100.0 * (base_fail - failed_att) / base_fail, 2)

        sim_lats = [x.avg_sim_verify_latency_ms for x in logs if x.avg_sim_verify_latency_ms > 0]
        mean_sim_ms = round(float(np.mean(sim_lats)), 2) if sim_lats else 0.0
        mean_plan_ms = round(float(np.mean([x.avg_plan_latency_ms for x in logs])), 3)

        out[suite_name] = {
            "method": agent.display_name,
            "suite": suite_name,
            "episodes": n_ep,
            "successes": n_succ,
            "success_rate_pct": sr_pct,
            "anomaly_episodes": len(anom_eps),
            "anomaly_recovery_rate_pct": rec_pct,
            "explicit_recover_triggered_episodes": len(trig_rec),
            "explicit_recover_healed_pct": healed_pct,
            "active_perception_trigger_rate_pct": active_pct,
            "total_grasp_attempts": total_att,
            "total_failed_attempts": failed_att,
            "invalid_attempt_reduction_vs_nosim_pct": invalid_red_pct,
            "sim_candidates_evaluated": total_cands,
            "sim_invalid_candidates_rejected": rej_cands,
            "sim_candidate_rejection_rate_pct": cand_rej_pct,
            "plan_or_policy_latency_ms": mean_plan_ms,
            "ddim_chunk_latency_ms": 0.0,
            "sim_verify_latency_ms": mean_sim_ms,
            "avg_env_steps": round(float(np.mean([x.total_env_steps for x in logs])), 1),
            "avg_final_xy_err_m": round(float(np.mean([x.final_xy_err_m for x in logs])), 4),
            "avg_final_tilt_deg": round(float(np.mean([x.final_tilt_deg for x in logs])), 2),
            "wall_time_sec": round(time.perf_counter() - t0, 2),
        }
        extra = (
            f" | FailRed: {invalid_red_pct:5.1f}% | CandPruned: {cand_rej_pct:4.1f}% | SimLat: {mean_sim_ms:6.1f} ms"
            if ablation_mode == "ours_full"
            else ""
        )
        print(
            f"[{agent.display_name:20s} | {suite_name:12s}] "
            f"SR: {n_succ:2d}/{n_ep} ({sr_pct:5.1f}%) | "
            f"Recov: {rec_pct:5.1f}% | ActiveView: {active_pct:5.1f}% | "
            f"FailedAtt: {failed_att:2d}{extra}"
        )

    env.close()
    if verifier is not None:
        verifier.close()
    return out


def run_latency_scaling_benchmark(num_trials: int = 8) -> Dict[str, Dict]:
    env = TiltRecoverPlaceEnv(
        suite_name="OOD-Tilt",
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_heights=256,
        camera_widths=256,
        camera_depths=True,
        horizon=420,
        seed=51001,
    )
    monitor = VisualStateMonitor(seed=42)
    trial_seeds = [51001 + i for i in range(num_trials)]
    configs = [
        ("Serial (W=1)", "serial", 1),
        ("Parallel (W=4)", "parallel", 4),
        ("Parallel (W=8)", "parallel", 8),
        ("Parallel (W=12)", "parallel", 12),
    ]

    scaling: Dict[str, Dict] = {}
    for label, mode, workers in configs:
        verifier = RolloutVerifier(
            num_candidates=16,
            num_workers=workers,
            mode=mode,
            friction_jitter=0.15,
            mass_jitter=0.15,
            seed=42,
        )
        obs_w = env.set_suite("OOD-Tilt", reset=True, seed=51001)
        st_w = monitor.observe(env, obs_w, use_wrist_cam=True)
        nom_w = GraspPlanParams(
            est_pillar_pos=st_w.est_pillar_pos.copy(),
            est_tilt_deg=float(st_w.est_tilt_deg),
            est_azimuth_rad=float(st_w.est_azimuth_rad),
            est_half_height=float(st_w.est_half_size[2]),
            est_half_width=float(st_w.est_half_size[0]),
            align_ratio=0.72,
            axial_offset=0.013 * float(st_w.est_size_scale),
        )
        verifier.verify_and_select(env, nom_w, st_w)

        lats: List[float] = []
        for s in trial_seeds:
            obs = env.set_suite("OOD-Tilt", reset=True, seed=s)
            st = monitor.observe(env, obs, use_wrist_cam=True)
            nom = GraspPlanParams(
                est_pillar_pos=st.est_pillar_pos.copy(),
                est_tilt_deg=float(st.est_tilt_deg),
                est_azimuth_rad=float(st.est_azimuth_rad),
                est_half_height=float(st.est_half_size[2]),
                est_half_width=float(st.est_half_size[0]),
                align_ratio=0.72,
                axial_offset=0.013 * float(st.est_size_scale),
            )
            t0 = time.perf_counter()
            verifier.verify_and_select(env, nom, st)
            lats.append((time.perf_counter() - t0) * 1000.0)

        verifier.close()
        mean_ms = float(np.mean(lats))
        scaling[label] = {
            "config": label,
            "mode": mode,
            "workers": workers,
            "mean_k16_latency_ms": round(mean_ms, 2),
            "median_k16_latency_ms": round(float(np.median(lats)), 2),
            "per_candidate_amortized_ms": round(mean_ms / 16.0, 2),
        }

    base_ms = scaling["Serial (W=1)"]["mean_k16_latency_ms"]
    for k, v in scaling.items():
        v["speedup_vs_serial"] = round(base_ms / max(1e-3, v["mean_k16_latency_ms"]), 2)
        print(
            f"[Latency Scaling | {k:15s}] K=16 Mean: {v['mean_k16_latency_ms']:7.2f} ms | "
            f"Per-Cand: {v['per_candidate_amortized_ms']:6.2f} ms | Speedup: {v['speedup_vs_serial']:.2f}x"
        )

    env.close()
    return scaling


def write_markdown_tables(
    all_eval: Dict[str, Dict[str, Dict]],
    scaling: Dict[str, Dict],
    episodes_per_suite: int,
    out_md: Path,
) -> None:
    lines: List[str] = [
        f"# ActiveSimLoop Full Quantitative Ablation Benchmark ({episodes_per_suite} Unseen Episodes / Suite)",
        "",
        f"- **Total Real Physics Episodes Evaluated**: `{episodes_per_suite * len(SUITES) * len(METHODS)}` "
        f"(`{len(METHODS)}` methods × `{len(SUITES)}` test suites × `{episodes_per_suite}` unseen seeds `50000+`)",
        "- **Hardware**: Windows Native + NVIDIA GeForce RTX 5070 (12GB VRAM, `sm_120`, PyTorch `cu128`)",
        "",
        "## 1. End-to-End Task Success Rate & OOD Generalization",
        "",
        "| Method | Active Wrist View | Sim-in-the-Loop ($K=16$) | `ID-Clean` SR (%) | `OOD-Tilt` SR (%) | `OOD-Occluded` SR (%) | **OOD Mean SR (%)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    flags = {
        "Baseline-IL": ("No", "No"),
        "Baseline-OpenLoop": ("No", "No"),
        "Ours (w/o SimVerify)": ("Yes", "No"),
        "Ours (Full)": ("**Yes**", "**Yes**"),
    }

    for m_name in METHODS:
        m_res = all_eval[m_name]
        sr_id = m_res["ID-Clean"]["success_rate_pct"]
        sr_tilt = m_res["OOD-Tilt"]["success_rate_pct"]
        sr_occ = m_res["OOD-Occluded"]["success_rate_pct"]
        ood_mean = round(0.5 * (sr_tilt + sr_occ), 2)
        f_av, f_sv = flags[m_name]
        bold = "**" if m_name == "Ours (Full)" else ""
        lines.append(
            f"| {bold}{m_name}{bold} | {f_av} | {f_sv} | "
            f"{sr_id:.1f}% ({m_res['ID-Clean']['successes']}/{episodes_per_suite}) | "
            f"{bold}{sr_tilt:.1f}%{bold} ({m_res['OOD-Tilt']['successes']}/{episodes_per_suite}) | "
            f"{bold}{sr_occ:.1f}%{bold} ({m_res['OOD-Occluded']['successes']}/{episodes_per_suite}) | "
            f"{bold}{ood_mean:.1f}%{bold} |"
        )

    lines.extend(
        [
            "",
            "## 2. Anomaly Self-Healing, Invalid Attempt Reduction & Per-Suite Telemetry",
            "",
            "| Suite | Method | Success Rate (%) | Anomaly Recovery (%) | Active View Trigger (%) | Failed Physical Attempts | Invalid Attempt Reduction (%) | Virtual Cand. Pruned (%) | Final XY Err (cm) | Final Tilt (deg) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for s_name in SUITES:
        for m_name in METHODS:
            r = all_eval[m_name][s_name]
            red_str = (
                f"**{r['invalid_attempt_reduction_vs_nosim_pct']:.1f}%**"
                if m_name == "Ours (Full)" and s_name != "ID-Clean"
                else ("—" if m_name != "Ours (Full)" else "0.0%")
            )
            pruned_str = (
                f"{r['sim_candidate_rejection_rate_pct']:.1f}% ({r['sim_invalid_candidates_rejected']}/{r['sim_candidates_evaluated']})"
                if m_name == "Ours (Full)"
                else "—"
            )
            lines.append(
                f"| `{s_name}` | `{m_name}` | {r['success_rate_pct']:.1f}% | "
                f"{r['anomaly_recovery_rate_pct']:.1f}% | {r['active_perception_trigger_rate_pct']:.1f}% | "
                f"{r['total_failed_attempts']} | {red_str} | {pruned_str} | "
                f"{r['avg_final_xy_err_m'] * 100.0:.2f} | {r['avg_final_tilt_deg']:.1f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Planning, Policy Inference & Sim-in-the-Loop Parallel Speedup Latency",
            "",
            "| Execution / Verifier Mode | Workers | Render Mode | GPU VRAM | $K=16$ Total Latency (ms) | Amortized / Candidate (ms) | Speedup vs Serial |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k, v in scaling.items():
        lines.append(
            f"| `{k}` | {v['workers']} | Pure Physics (Headless) | 0 MB | "
            f"{v['mean_k16_latency_ms']:.2f} | {v['per_candidate_amortized_ms']:.2f} | **{v['speedup_vs_serial']:.2f}x** |"
        )

    il_id = all_eval["Baseline-IL"]["ID-Clean"]
    lines.extend(
        [
            "",
            f"- **`Baseline-IL` Diffusion Policy (10-step DDIM, `bf16` on RTX 5070)**: `{il_id['ddim_chunk_latency_ms']:.2f} ms` per 8-step action chunk (`{il_id['plan_or_policy_latency_ms']:.2f} ms/step` amortized).",
            f"- **System 2 Planner (`VLMPlannerClient` Mock / Rule Engine)**: `{all_eval['Ours (Full)']['OOD-Occluded']['plan_or_policy_latency_ms']:.3f} ms/call` (0 MB local VRAM; `.env` plug-and-play cloud OpenAI-compatible VLM API).",
            "",
        ]
    )
    out_md.write_text("\n".join(lines), encoding="utf-8")


def save_publication_summary_chart(
    all_eval: Dict[str, Dict[str, Dict]],
    scaling: Dict[str, Dict],
    episodes_per_suite: int,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=170, gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel A: 4-Method x 3-Suite Success Rate
    x = np.arange(len(SUITES))
    w = 0.19
    colors = ["#94a3b8", "#f59e0b", "#3b82f6", "#10b981"]
    for idx, (m_name, col) in enumerate(zip(METHODS, colors)):
        vals = [all_eval[m_name][s]["success_rate_pct"] for s in SUITES]
        bars = axes[0].bar(x + (idx - 1.5) * w, vals, w, label=m_name, color=col, edgecolor="#1e293b", linewidth=0.8)
        for b in bars:
            h = b.get_height()
            lbl_txt = "100%" if h >= 99.95 else f"{h:.1f}%"
            axes[0].text(
                b.get_x() + b.get_width() / 2.0,
                h + 1.5,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
            )
    axes[0].set_ylim(0, 114)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(SUITES, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Task Success Rate (%)", fontsize=10)
    axes[0].set_title(
        f"(A) End-to-End Task Success Rate ({episodes_per_suite} Unseen Eps/Suite)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(frameon=True, fontsize=8.3, ncol=2, loc="upper right")

    # Panel B: Real-World Failed Attempts Reduction (Ours w/o SimVerify vs Ours Full on OOD suites)
    ood_suites = ["OOD-Tilt", "OOD-Occluded"]
    xo = np.arange(len(ood_suites))
    f_nosim = [all_eval["Ours (w/o SimVerify)"][s]["total_failed_attempts"] for s in ood_suites]
    f_full = [all_eval["Ours (Full)"][s]["total_failed_attempts"] for s in ood_suites]
    reds = [all_eval["Ours (Full)"][s]["invalid_attempt_reduction_vs_nosim_pct"] for s in ood_suites]

    b_ns = axes[1].bar(xo - 0.17, f_nosim, 0.32, label="Ours (w/o SimVerify)", color="#3b82f6", edgecolor="#1e293b")
    b_fl = axes[1].bar(xo + 0.17, f_full, 0.32, label="Ours (Full + K=16 SimVerify)", color="#10b981", edgecolor="#1e293b")
    axes[1].set_xticks(xo)
    axes[1].set_xticklabels(ood_suites, fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Failed Physical Grasp/Place Attempts", fontsize=10)
    axes[1].set_title("(B) Physical Trial-and-Error Reduction", fontsize=10.5, fontweight="bold")
    axes[1].set_ylim(0, max(f_nosim + [10]) * 1.24)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(frameon=True, fontsize=8.5)

    for bar in b_ns:
        v = int(bar.get_height())
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    for bar, red in zip(b_fl, reds):
        v = int(bar.get_height())
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 1.2,
            f"{v}\n(-{red:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=8.5,
            color="#047857",
        )

    # Panel C: Sim-in-the-Loop Parallel Speedup
    cfg_labels = list(scaling.keys())
    short_labels = ["Serial\n(W=1)", "Parallel\n(W=4)", "Parallel\n(W=8)", "Parallel\n(W=12)"]
    lats = [scaling[k]["mean_k16_latency_ms"] for k in cfg_labels]
    spds = [scaling[k]["speedup_vs_serial"] for k in cfg_labels]
    b_sp = axes[2].bar(
        short_labels,
        lats,
        color=["#94a3b8", "#60a5fa", "#2563eb", "#1d4ed8"],
        width=0.52,
        edgecolor="#1e293b",
    )
    axes[2].set_ylabel("K=16 Rollout Verification Latency (ms)", fontsize=10)
    axes[2].set_title("(C) Pure-Physics Headless Parallel Speedup", fontsize=10.5, fontweight="bold")
    axes[2].set_ylim(0, max(lats) * 1.20)
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar, lat, spd in zip(b_sp, lats, spds):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            lat + max(lats) * 0.025,
            f"{lat:.0f} ms\n({spd:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(str(out_png))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=40, help="Unseen episodes per method x suite (30~50)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel headless physics workers for Ours (Full)")
    parser.add_argument("--base-seed", type=int, default=50000)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate plot/markdown from saved JSON")
    args = parser.parse_args()

    res_dir = PROJECT_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    json_path = res_dir / "benchmark_results.json"
    if args.plot_only and json_path.is_file():
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        write_markdown_tables(saved["ablation_matrix"], saved["latency_scaling"], saved["episodes_per_suite"], res_dir / "benchmark_table.md")
        save_publication_summary_chart(saved["ablation_matrix"], saved["latency_scaling"], saved["episodes_per_suite"], res_dir / "ablation_summary_chart.png")
        print(f"[Regenerated] {res_dir / 'ablation_summary_chart.png'}")
        return
    ckpt_path = PROJECT_ROOT / "checkpoints" / "baseline_il_diffusion.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing trained Baseline-IL checkpoint: {ckpt_path}")

    print("=" * 84)
    print(
        f" ActiveSimLoop Phase 5: Full Quantitative Ablation Benchmark "
        f"({len(METHODS)} Methods x {len(SUITES)} Suites x {args.episodes} Eps = {len(METHODS)*len(SUITES)*args.episodes} Episodes)"
    )
    print("=" * 84)
    t_total = time.perf_counter()

    il_res = run_baseline_il_eval(ckpt_path, episodes_per_suite=args.episodes, base_eval_seed=args.base_seed)
    ol_res = run_closed_loop_eval("open_loop", episodes_per_suite=args.episodes, base_eval_seed=args.base_seed)
    ns_res = run_closed_loop_eval("ours_no_sim", episodes_per_suite=args.episodes, base_eval_seed=args.base_seed)
    fl_res = run_closed_loop_eval(
        "ours_full",
        episodes_per_suite=args.episodes,
        base_eval_seed=args.base_seed,
        num_workers=args.workers,
        nosim_ref=ns_res,
    )

    scaling = run_latency_scaling_benchmark(num_trials=8)

    all_eval = {
        "Baseline-IL": il_res,
        "Baseline-OpenLoop": ol_res,
        "Ours (w/o SimVerify)": ns_res,
        "Ours (Full)": fl_res,
    }

    # 1. Save main CSV
    csv_path = res_dir / "benchmark_results.csv"
    fieldnames = [
        "method",
        "suite",
        "episodes",
        "successes",
        "success_rate_pct",
        "anomaly_episodes",
        "anomaly_recovery_rate_pct",
        "explicit_recover_triggered_episodes",
        "explicit_recover_healed_pct",
        "active_perception_trigger_rate_pct",
        "total_grasp_attempts",
        "total_failed_attempts",
        "invalid_attempt_reduction_vs_nosim_pct",
        "sim_candidates_evaluated",
        "sim_invalid_candidates_rejected",
        "sim_candidate_rejection_rate_pct",
        "plan_or_policy_latency_ms",
        "ddim_chunk_latency_ms",
        "sim_verify_latency_ms",
        "avg_env_steps",
        "avg_final_xy_err_m",
        "avg_final_tilt_deg",
        "wall_time_sec",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for m_name in METHODS:
            for s_name in SUITES:
                writer.writerow(all_eval[m_name][s_name])

    # 2. Save latency scaling CSV
    lat_csv_path = res_dir / "latency_scaling.csv"
    with open(lat_csv_path, "w", newline="", encoding="utf-8") as lf:
        writer = csv.DictWriter(
            lf,
            fieldnames=[
                "config",
                "mode",
                "workers",
                "mean_k16_latency_ms",
                "median_k16_latency_ms",
                "per_candidate_amortized_ms",
                "speedup_vs_serial",
            ],
        )
        writer.writeheader()
        for row in scaling.values():
            writer.writerow(row)

    # 3. Save Markdown tables
    md_path = res_dir / "benchmark_table.md"
    write_markdown_tables(all_eval, scaling, args.episodes, md_path)

    # 4. Save 3-panel publication chart
    chart_path = res_dir / "ablation_summary_chart.png"
    save_publication_summary_chart(all_eval, scaling, args.episodes, chart_path)

    # 5. Save master JSON report
    json_path = res_dir / "benchmark_results.json"
    summary_payload = {
        "project": "ActiveSimLoop",
        "phase": "Phase 5",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "episodes_per_suite": args.episodes,
        "total_episodes_evaluated": len(METHODS) * len(SUITES) * args.episodes,
        "base_eval_seed": args.base_seed,
        "total_wall_time_sec": round(time.perf_counter() - t_total, 2),
        "ablation_matrix": all_eval,
        "latency_scaling": scaling,
        "artifacts": {
            "csv": str(csv_path),
            "latency_csv": str(lat_csv_path),
            "markdown": str(md_path),
            "chart": str(chart_path),
        },
    }
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("-" * 84)
    print(f"[Saved] Ablation CSV     -> {csv_path}")
    print(f"[Saved] Latency CSV      -> {lat_csv_path}")
    print(f"[Saved] Markdown Table   -> {md_path}")
    print(f"[Saved] Publication Plot -> {chart_path}")
    print(f"[Saved] Master JSON      -> {json_path}")
    print("=" * 84)
    print(" PHASE 5 FULL BENCHMARK COMPLETED SUCCESSFULLY!")
    print("=" * 84)


if __name__ == "__main__":
    main()
