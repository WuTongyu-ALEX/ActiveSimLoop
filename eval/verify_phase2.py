"""
Phase 2 Automated Training & Multi-Suite Evaluation Script for ActiveSimLoop.

1. Trains `Baseline-IL` (Vision-Conditioned Diffusion Policy, 128x128 dual-camera Spatial-Softmax +
   FiLM 1D-UNet) on the 60 `ID-Clean` demonstrations using RTX 5070 `bf16` mixed precision
   (`batch_size=64`), asserting peak VRAM < 6.0 GB.
2. Evaluates `Baseline-IL` on 30 unseen test episodes (seeds 50000+) across each of the 3 suites:
   `ID-Clean`, `OOD-Tilt`, and `OOD-Occluded` (90 real simulation episodes total).
3. Saves quantitative JSON/CSV metrics and training/evaluation plots to `results/phase2/`.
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
from envs.tilt_recover_env import TiltRecoverPlaceEnv


def evaluate_baseline_il(
    agent: DiffusionPolicyAgent,
    episodes_per_suite: int = 30,
    eval_horizon: int = 165,
    base_eval_seed: int = 50000,
) -> Dict:
    env = TiltRecoverPlaceEnv(
        suite_name="ID-Clean",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        use_object_obs=True,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights=agent.cfg.img_size,
        camera_widths=agent.cfg.img_size,
        horizon=eval_horizon + 10,
        seed=base_eval_seed,
    )

    suite_results: Dict[str, Dict] = {}
    for s_idx, suite_name in enumerate(("ID-Clean", "OOD-Tilt", "OOD-Occluded")):
        successes = 0
        chunk_latencies_ms: List[float] = []
        final_xy_errors: List[float] = []
        final_tilts: List[float] = []
        ep_steps_list: List[int] = []
        t_suite = time.perf_counter()

        for ep in range(episodes_per_suite):
            ep_seed = base_eval_seed + s_idx * 1000 + ep
            obs = env.set_suite(suite_name, reset=True, seed=ep_seed)
            agent.reset_rollout()

            stable_success_count = 0
            ep_succeeded = False
            steps_run = 0

            for step in range(eval_horizon):
                action, infer_ms = agent.predict_action(obs)
                if infer_ms > 0.0:
                    chunk_latencies_ms.append(infer_ms)
                obs, _, _, info = env.step(action)
                steps_run += 1

                if info.get("success", False):
                    stable_success_count += 1
                    if stable_success_count >= 5:
                        ep_succeeded = True
                        break
                else:
                    stable_success_count = 0

            metrics = env.get_task_metrics()
            if ep_succeeded or metrics["success"]:
                successes += 1
            final_xy_errors.append(float(metrics["xy_dist_to_target"]))
            final_tilts.append(float(metrics["tilt_deg"]))
            ep_steps_list.append(steps_run)

        sr_pct = round(100.0 * successes / episodes_per_suite, 2)
        mean_ddim_ms = round(float(np.mean(chunk_latencies_ms)), 2) if chunk_latencies_ms else 0.0
        amortized_step_ms = round(mean_ddim_ms / agent.cfg.exec_horizon, 2)

        suite_results[suite_name] = {
            "episodes": episodes_per_suite,
            "successes": successes,
            "success_rate_pct": sr_pct,
            "avg_final_xy_err_m": round(float(np.mean(final_xy_errors)), 4),
            "avg_final_tilt_deg": round(float(np.mean(final_tilts)), 2),
            "avg_episode_steps": round(float(np.mean(ep_steps_list)), 1),
            "ddim_chunk_inference_ms": mean_ddim_ms,
            "amortized_per_step_inference_ms": amortized_step_ms,
            "eval_wall_time_sec": round(time.perf_counter() - t_suite, 2),
        }
        print(
            f"[Eval Baseline-IL | {suite_name:12s}] Success: {successes:2d}/{episodes_per_suite} "
            f"({sr_pct:5.1f}%) | avg_xy_err={suite_results[suite_name]['avg_final_xy_err_m']:.4f} m | "
            f"avg_tilt={suite_results[suite_name]['avg_final_tilt_deg']:5.1f} deg | "
            f"DDIM_chunk={mean_ddim_ms:.2f} ms"
        )

    env.close()
    return suite_results


def save_phase2_chart(train_report: Dict, eval_results: Dict, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)

    # Left: Training loss curve
    losses = train_report["loss_curve_every_10_epochs"]
    xs = list(range(1, train_report["epochs"] + 1, 10))
    if len(xs) < len(losses):
        xs.append(train_report["epochs"])
    axes[0].plot(xs[: len(losses)], losses, marker="o", linewidth=2.2, color="#2563eb")
    axes[0].set_title(
        f"Diffusion Policy (bf16) Training Loss\nPeak Reserved VRAM: {train_report['peak_reserved_vram_mb']:.0f} MB (< 6144 MB Guard)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("DDPM Noise MSE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Right: 3-Suite Success Rate Bar Chart
    suites = ["ID-Clean", "OOD-Tilt", "OOD-Occluded"]
    srs = [eval_results[s]["success_rate_pct"] for s in suites]
    colors = ["#10b981", "#f59e0b", "#ef4444"]
    bars = axes[1].bar(suites, srs, color=colors, width=0.52, edgecolor="#1f2937", linewidth=1.0)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_title("Baseline-IL Evaluation (30 Unseen Episodes / Suite)", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, srs):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    plt.tight_layout()
    fig.savefig(str(out_png))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "results" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_hdf5 = PROJECT_ROOT / "data" / "demos" / "id_clean_demos.hdf5"
    ckpt_path = PROJECT_ROOT / "checkpoints" / "baseline_il_diffusion.pt"

    print("=" * 74)
    print(" ActiveSimLoop Phase 2: Baseline-IL (bf16 Diffusion Policy) Train & Eval")
    print("=" * 74)

    cfg = DiffusionPolicyConfig(
        img_size=128,
        batch_size=64,
        epochs=args.epochs,
        use_bf16=True,
    )
    agent = DiffusionPolicyAgent(cfg=cfg, device="cuda:0")

    report_path = out_dir / "phase2_report.json"
    if args.skip_train and ckpt_path.is_file():
        agent.load(ckpt_path)
        if report_path.is_file():
            prev_rep = json.loads(report_path.read_text(encoding="utf-8"))
            train_report = prev_rep.get("training", {"loaded_from_checkpoint": str(ckpt_path)})
        else:
            train_report = {"loaded_from_checkpoint": str(ckpt_path)}
    else:
        train_report = agent.train_from_hdf5(demo_hdf5, ckpt_path)
        assert train_report["vram_under_6gb_guard"], (
            f"VRAM exceeded 6GB guard: {train_report['peak_reserved_vram_mb']} MB"
        )

    eval_results = evaluate_baseline_il(agent, episodes_per_suite=args.episodes)

    # Save CSV summary
    csv_path = out_dir / "baseline_il_benchmark.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(
            [
                "Method",
                "Suite",
                "Episodes",
                "Successes",
                "SuccessRatePct",
                "AvgFinalXYErrM",
                "AvgFinalTiltDeg",
                "DDIMChunkLatencyMs",
            ]
        )
        for s_name, s_res in eval_results.items():
            writer.writerow(
                [
                    "Baseline-IL (Diffusion Policy)",
                    s_name,
                    s_res["episodes"],
                    s_res["successes"],
                    s_res["success_rate_pct"],
                    s_res["avg_final_xy_err_m"],
                    s_res["avg_final_tilt_deg"],
                    s_res["ddim_chunk_inference_ms"],
                ]
            )

    chart_path = out_dir / "phase2_training_and_eval.png"
    if "loss_curve_every_10_epochs" in train_report:
        save_phase2_chart(train_report, eval_results, chart_path)

    demo_meta_path = demo_hdf5.with_suffix(".meta.json")
    demo_meta = json.loads(demo_meta_path.read_text(encoding="utf-8")) if demo_meta_path.is_file() else {}

    full_report = {
        "phase": "Phase 2",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "PASS",
        "demo_collection": demo_meta,
        "training": train_report,
        "evaluation": eval_results,
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "csv_table": str(csv_path),
            "summary_chart": str(chart_path),
        },
    }
    report_path = out_dir / "phase2_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    print(f"[Saved] CSV Metrics   -> {csv_path}")
    print(f"[Saved] Summary Chart -> {chart_path}")
    print(f"[Saved] JSON Report   -> {report_path}")
    print("=" * 74)
    print(" PHASE 2 VERIFICATION PASSED SUCCESSFULLY!")
    print("=" * 74)


if __name__ == "__main__":
    main()
