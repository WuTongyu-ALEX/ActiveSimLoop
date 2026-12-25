"""
Expert Demonstration Collector for ActiveSimLoop (`Baseline-IL` training set).

Collects N (default 60) successful demonstrations ONLY in the `ID-Clean` suite
using the compliant OSC_POSE expert skill primitives, saving:
    - `agentview_rgb`        : (T, 128, 128, 3) uint8
    - `wrist_rgb`            : (T, 128, 128, 3) uint8
    - `proprio`              : (T, 9) float32 [eef_pos(3), eef_quat(4), gripper_qpos(2)]
    - `actions`              : (T, 7) float32 [dx, dy, dz, dRx, dRy, dRz, gripper]
into an HDF5 dataset (`data/demos/id_clean_demos.hdf5`).
"""

from __future__ import annotations

import argparse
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

import h5py
import numpy as np

from controllers.skill_primitives import execute_clean_expert_pick_and_place
from envs.tilt_recover_env import TiltRecoverPlaceEnv


def extract_proprio(obs: Dict) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
            np.asarray(obs["robot0_eef_quat"], dtype=np.float32),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
        ],
        axis=0,
    )


def collect_id_clean_demos(
    num_demos: int = 60,
    img_size: int = 128,
    out_hdf5: Path = PROJECT_ROOT / "data" / "demos" / "id_clean_demos.hdf5",
    base_seed: int = 10000,
) -> Dict:
    out_hdf5.parent.mkdir(parents=True, exist_ok=True)

    env = TiltRecoverPlaceEnv(
        suite_name="ID-Clean",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        use_object_obs=True,
        camera_names=("agentview", "robot0_eye_in_hand"),
        camera_heights=img_size,
        camera_widths=img_size,
        horizon=220,
        seed=base_seed,
    )

    t_start = time.perf_counter()
    collected = 0
    attempts = 0
    total_steps = 0
    ep_lengths: List[int] = []

    with h5py.File(out_hdf5, "w") as h5f:
        data_grp = h5f.create_group("data")
        while collected < num_demos and attempts < num_demos * 2:
            ep_seed = base_seed + attempts
            attempts += 1
            env.set_suite("ID-Clean", reset=True, seed=ep_seed)

            buf_agent: List[np.ndarray] = []
            buf_wrist: List[np.ndarray] = []
            buf_proprio: List[np.ndarray] = []
            buf_actions: List[np.ndarray] = []

            def _record_step(pre_obs: Dict, action: np.ndarray, info: Dict):
                buf_agent.append(np.asarray(pre_obs["agentview_image"], dtype=np.uint8))
                buf_wrist.append(np.asarray(pre_obs["robot0_eye_in_hand_image"], dtype=np.uint8))
                buf_proprio.append(extract_proprio(pre_obs))
                buf_actions.append(np.asarray(action, dtype=np.float32))

            success, _ = execute_clean_expert_pick_and_place(
                env,
                step_hook=_record_step,
                fixed_cadence=True,
            )
            if not success or len(buf_actions) == 0:
                continue

            ep_grp = data_grp.create_group(f"demo_{collected:03d}")
            ep_grp.create_dataset("agentview_rgb", data=np.stack(buf_agent, axis=0), compression="gzip", compression_opts=2)
            ep_grp.create_dataset("wrist_rgb", data=np.stack(buf_wrist, axis=0), compression="gzip", compression_opts=2)
            ep_grp.create_dataset("proprio", data=np.stack(buf_proprio, axis=0))
            ep_grp.create_dataset("actions", data=np.stack(buf_actions, axis=0))
            ep_grp.attrs["seed"] = ep_seed
            ep_grp.attrs["num_steps"] = len(buf_actions)

            collected += 1
            total_steps += len(buf_actions)
            ep_lengths.append(len(buf_actions))

            if collected % 10 == 0 or collected == num_demos:
                elapsed = time.perf_counter() - t_start
                print(
                    f"[CollectDemos] {collected}/{num_demos} successful ID-Clean demos "
                    f"(attempts={attempts}, total_steps={total_steps}, elapsed={elapsed:.1f}s)"
                )

        data_grp.attrs["num_demos"] = collected
        data_grp.attrs["total_steps"] = total_steps
        data_grp.attrs["img_size"] = img_size
        data_grp.attrs["suite_name"] = "ID-Clean"

    env.close()
    elapsed_total = time.perf_counter() - t_start

    if collected < num_demos:
        raise RuntimeError(f"Only collected {collected}/{num_demos} successful demos after {attempts} attempts.")

    summary = {
        "suite_name": "ID-Clean",
        "num_demos": collected,
        "attempts": attempts,
        "expert_collection_success_rate_pct": round(100.0 * collected / max(1, attempts), 2),
        "total_transitions": total_steps,
        "avg_episode_steps": round(float(np.mean(ep_lengths)), 2),
        "image_resolution": [img_size, img_size],
        "dataset_path": str(out_hdf5),
        "dataset_size_mb": round(out_hdf5.stat().st_size / (1024**2), 2),
        "collection_time_sec": round(elapsed_total, 2),
    }

    meta_path = out_hdf5.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-demos", type=int, default=60)
    parser.add_argument("--img-size", type=int, default=128)
    args = parser.parse_args()

    summary = collect_id_clean_demos(num_demos=args.num_demos, img_size=args.img_size)
    print("[CollectDemos Summary]", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
