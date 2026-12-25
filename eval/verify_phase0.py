"""
Phase 0 Verification Script for ActiveSimLoop
Validates:
1. Windows native Python 3.10 environment
2. PyTorch CUDA 12.8 (cu128) & NVIDIA RTX 5070 (Blackwell sm_120) bf16 kernel execution
3. MuJoCo & mujoco-warp availability
4. robosuite Franka Panda + OSC_POSE + dual-camera (agentview & robot0_eye_in_hand) offscreen rendering
"""

import json
import os
import platform
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.win_platform import setup_windows_runtime

setup_windows_runtime()

import cv2
import imageio
import numpy as np
import torch
import yaml


def get_osc_controller_config():
    """Load OSC_POSE controller config compatibly across robosuite 1.4.x and 1.5.x."""
    import robosuite as suite

    # robosuite 1.5+ composite controller API
    try:
        from robosuite.controllers import load_composite_controller_config

        cfg = load_composite_controller_config(controller="BASIC")
        return cfg, "robosuite>=1.5_BASIC_OSC_POSE"
    except ImportError:
        pass

    # robosuite 1.4.x controller API
    from robosuite.controllers import load_controller_config

    cfg = load_controller_config(default_controller="OSC_POSE")
    return cfg, "robosuite_1.4_OSC_POSE"


def verify_gpu_and_torch() -> dict:
    info = {
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if not info["cuda_available"]:
        raise RuntimeError("CUDA is NOT available in PyTorch! Check cu128 installation.")

    device_id = 0
    props = torch.cuda.get_device_properties(device_id)
    cap_major, cap_minor = torch.cuda.get_device_capability(device_id)
    arch_tag = f"sm_{cap_major}{cap_minor}"

    info.update(
        {
            "gpu_name": torch.cuda.get_device_name(device_id),
            "compute_capability": f"{cap_major}.{cap_minor}",
            "arch_tag": arch_tag,
            "total_vram_mb": round(props.total_memory / (1024**2), 1),
            "arch_list_compiled": torch.cuda.get_arch_list(),
        }
    )

    # Verify actual sm_120 CUDA kernel + bf16 mixed precision execution
    t0 = time.perf_counter()
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = x @ x.T
    torch.cuda.synchronize()
    info["bf16_matmul_ok"] = bool(y.shape == (1024, 1024) and not torch.isnan(y).any().item())
    info["bf16_test_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    info["allocated_vram_mb_after_test"] = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    return info


def verify_mujoco_and_warp() -> dict:
    import mujoco

    mj_info = {
        "mujoco_version": mujoco.__version__,
        "mujoco_warp_installed": False,
        "mujoco_warp_usable": False,
        "mujoco_warp_note": "",
    }
    try:
        import warp as wp
        import mujoco_warp as mjw

        mj_info["mujoco_warp_installed"] = True
        mj_info["warp_version"] = getattr(wp, "__version__", "unknown")
        wp.init()
        xml = """
        <mujoco>
          <worldbody>
            <light pos="0 0 2"/>
            <geom type="plane" size="2 2 0.1"/>
            <body pos="0 0 0.5">
              <freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
            </body>
          </worldbody>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml)
        mjw_m = mjw.put_model(m)
        mjw_d = mjw.make_data(m, nworld=16)
        mjw.step(mjw_m, mjw_d)
        mj_info["mujoco_warp_usable"] = True
        mj_info["mujoco_warp_note"] = "16-world GPU parallel physics step succeeded on RTX 5070"
    except Exception as exc:
        mj_info["mujoco_warp_note"] = f"{type(exc).__name__}: {exc}"
    return mj_info


def verify_robosuite_dual_cameras(out_dir: Path) -> dict:
    import robosuite as suite
    import robosuite.macros as macros

    macros.IMAGE_CONVENTION = "opencv"
    ctrl_cfg, ctrl_tag = get_osc_controller_config()

    t_init = time.perf_counter()
    env = suite.make(
        env_name="Lift",
        robots="Panda",
        controller_configs=ctrl_cfg,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=512,
        camera_widths=512,
        control_freq=20,
        horizon=200,
    )
    obs = env.reset()
    init_ms = (time.perf_counter() - t_init) * 1000.0

    # Execute 5 warm-up OSC_POSE control steps
    action_dim = env.action_dim
    step_times = []
    for _ in range(5):
        action = np.zeros(action_dim, dtype=np.float64)
        action[2] = -0.05  # slight downward motion
        ts = time.perf_counter()
        obs, reward, done, info = env.step(action)
        step_times.append((time.perf_counter() - ts) * 1000.0)

    img_agent = obs["agentview_image"]
    img_wrist = obs["robot0_eye_in_hand_image"]

    assert img_agent.shape == (512, 512, 3), f"Unexpected agentview shape: {img_agent.shape}"
    assert img_wrist.shape == (512, 512, 3), f"Unexpected wrist shape: {img_wrist.shape}"
    assert float(img_agent.std()) > 5.0, "agentview image appears blank!"
    assert float(img_wrist.std()) > 5.0, "robot0_eye_in_hand image appears blank!"

    out_dir.mkdir(parents=True, exist_ok=True)
    agent_path = out_dir / "agentview.png"
    wrist_path = out_dir / "robot0_eye_in_hand.png"
    combo_path = out_dir / "dual_camera_preview.png"

    imageio.imwrite(str(agent_path), img_agent)
    imageio.imwrite(str(wrist_path), img_wrist)

    # Create labeled side-by-side preview
    left_bgr = cv2.cvtColor(img_agent.copy(), cv2.COLOR_RGB2BGR)
    right_bgr = cv2.cvtColor(img_wrist.copy(), cv2.COLOR_RGB2BGR)
    cv2.putText(
        left_bgr,
        "agentview (3rd-Person Camera)",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        right_bgr,
        "robot0_eye_in_hand (Wrist Camera)",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    combo_bgr = np.concatenate([left_bgr, right_bgr], axis=1)
    combo_rgb = cv2.cvtColor(combo_bgr, cv2.COLOR_BGR2RGB)
    imageio.imwrite(str(combo_path), combo_rgb)

    for p in (agent_path, wrist_path, combo_path):
        assert p.is_file() and p.stat().st_size > 1024, f"Failed to write image file: {p}"

    env.close()

    return {
        "robosuite_version": suite.__version__,
        "controller_mode": ctrl_tag,
        "action_dim": int(action_dim),
        "env_init_ms": round(init_ms, 1),
        "avg_dual_cam_step_ms": round(float(np.mean(step_times)), 2),
        "agentview_shape": list(img_agent.shape),
        "agentview_mean_pixel": round(float(img_agent.mean()), 2),
        "wrist_shape": list(img_wrist.shape),
        "wrist_mean_pixel": round(float(img_wrist.mean()), 2),
        "saved_files": {
            "agentview": str(agent_path),
            "robot0_eye_in_hand": str(wrist_path),
            "dual_camera_preview": str(combo_path),
        },
    }


def main():
    project_root = Path(__file__).resolve().parents[1]
    out_dir = project_root / "results" / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print(" ActiveSimLoop Phase 0: Hardware & Dual-Camera Simulation Check")
    print("=" * 68)

    gpu_report = verify_gpu_and_torch()
    print(f"[GPU] CUDA: {gpu_report['cuda_available']}")
    print(
        f"[GPU] Device: {gpu_report['gpu_name']} "
        f"({gpu_report['arch_tag']}, Compute {gpu_report['compute_capability']}, "
        f"VRAM: {gpu_report['total_vram_mb']} MB)"
    )
    print(
        f"[PyTorch] Version: {gpu_report['torch_version']} (CUDA {gpu_report['torch_cuda_version']}), "
        f"bf16 MatMul OK: {gpu_report['bf16_matmul_ok']} ({gpu_report['bf16_test_ms']} ms)"
    )

    mj_report = verify_mujoco_and_warp()
    print(
        f"[MuJoCo] Version: {mj_report['mujoco_version']} | "
        f"mujoco-warp installed: {mj_report['mujoco_warp_installed']} | "
        f"usable: {mj_report['mujoco_warp_usable']} ({mj_report['mujoco_warp_note']})"
    )

    rs_report = verify_robosuite_dual_cameras(out_dir)
    print(
        f"[Robosuite] Version: {rs_report['robosuite_version']} | "
        f"Controller: {rs_report['controller_mode']} (action_dim={rs_report['action_dim']})"
    )
    print(
        f"[Cameras] Rendered agentview {rs_report['agentview_shape']} & "
        f"robot0_eye_in_hand {rs_report['wrist_shape']} "
        f"(avg step latency: {rs_report['avg_dual_cam_step_ms']} ms)"
    )

    full_report = {
        "phase": "Phase 0",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "PASS",
        "gpu_and_torch": gpu_report,
        "mujoco_and_warp": mj_report,
        "robosuite_dual_camera": rs_report,
    }
    report_path = out_dir / "phase0_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    print(f"[Report] Saved JSON metrics -> {report_path}")
    print("=" * 68)
    print(" PHASE 0 VERIFICATION PASSED SUCCESSFULLY!")
    print("=" * 68)


if __name__ == "__main__":
    main()
