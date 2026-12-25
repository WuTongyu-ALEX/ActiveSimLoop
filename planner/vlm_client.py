"""
Unified System 2 VLM Planner Client (`planner/vlm_client.py`).

Supports two seamlessly switchable backends (0 local GPU VRAM usage in both modes):
    1. `mode="mock"` (default): Deterministic spatial-reasoning & rule-based System 2 planner
       consuming the structured visual perception summary for zero-cost offline testing & CI.
    2. `mode="api"`: Cloud OpenAI-SDK compatible multimodal VLM client (supports Qwen-VL,
       GPT-4o, Gemini, DeepSeek-VL, etc. via `.env` `VLM_API_KEY` / `VLM_BASE_URL` / `VLM_MODEL_NAME`),
       sending dual-camera JPEG frames + structured perception context and parsing JSON plans.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
from dotenv import load_dotenv
import numpy as np

from perception.state_monitor import PerceivedState


@dataclass
class VLMPlanDecision:
    """Structured high-level action decision returned by System 2 VLM."""

    action_primitive: str  # "ACTIVE_OBSERVE" | "GRASP_UPRIGHT_PLACE" | "NUDGE_UPRIGHT" | "REGRASP_RECOVER" | "COMPLETE"
    reasoning: str
    recommended_align_ratio: float
    recommended_axial_offset: float
    recommended_yaw_offset_rad: float
    latency_ms: float
    backend_used: str


SYSTEM_PROMPT = """You are the System 2 Embodied Manipulation Planner for a Franka Panda robot arm equipped with:
1. `agentview`: fixed 3rd-person global camera (may be blocked by a dark occluder wall).
2. `robot0_eye_in_hand`: movable wrist RGB-D camera.

Task: Pick up the Crimson-Red pillar with the Bright-Gold top cap and place it standing upright (Gold cap UP, tilt < 10 deg) inside the Emerald-Green circular target coaster.

Respond ONLY with a valid JSON object matching this schema:
{
  "action_primitive": "ACTIVE_OBSERVE" | "GRASP_UPRIGHT_PLACE" | "NUDGE_UPRIGHT" | "REGRASP_RECOVER" | "COMPLETE",
  "reasoning": "concise physical diagnosis",
  "recommended_align_ratio": float between 0.0 and 0.95,
  "recommended_axial_offset": float between -0.008 and 0.024,
  "recommended_yaw_offset_rad": float between -0.4 and 0.4
}
Rules:
- If `agentview_occluded` is true and `active_sweep_done` is false (or `pose_confident` is false), choose "ACTIVE_OBSERVE".
- If `task_visually_complete` is true, choose "COMPLETE".
- If `on_target_coaster` is true and `10 <= est_tilt_deg <= 21`, choose "NUDGE_UPRIGHT".
- If `recovery_attempt > 0`, choose "REGRASP_RECOVER" with adjusted axial_offset/align_ratio.
- Otherwise choose "GRASP_UPRIGHT_PLACE".
"""


class VLMPlannerClient:
    """Unified System 2 planner with zero local GPU memory footprint."""

    def __init__(
        self,
        mode: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 350,
        env_file: Optional[Path] = None,
    ):
        if env_file is not None and env_file.is_file():
            load_dotenv(dotenv_path=env_file, override=False)
        else:
            load_dotenv(override=False)

        self.mode = (mode or os.environ.get("VLM_MODE", "mock")).strip().lower()
        self.model_name = model_name or os.environ.get("VLM_MODEL_NAME", "qwen-vl-max")
        self.api_key = api_key or os.environ.get("VLM_API_KEY", "")
        self.base_url = base_url or os.environ.get("VLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None

    def set_mode(self, mode: str) -> None:
        """One-click switch between `'mock'` and `'api'`."""
        mode = mode.strip().lower()
        if mode not in ("mock", "api"):
            raise ValueError(f"Unsupported VLM mode '{mode}'. Choose 'mock' or 'api'.")
        self.mode = mode

    def _get_openai_client(self):
        if self._client is None:
            if not self.api_key or self.api_key == "your_api_key_here":
                raise RuntimeError(
                    "VLM_MODE='api' requested, but VLM_API_KEY is not configured in environment or .env!"
                )
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=20.0)
        return self._client

    @staticmethod
    def _encode_rgb_to_data_uri(rgb_img: np.ndarray, max_dim: int = 256) -> str:
        img = rgb_img
        if img.shape[0] > max_dim or img.shape[1] > max_dim:
            img = cv2.resize(img, (max_dim, max_dim), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode camera frame for VLM API.")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def plan(
        self,
        state: PerceivedState,
        obs: Optional[Dict] = None,
        active_sweep_done: bool = False,
        recovery_attempt: int = 0,
        allow_active_observe: bool = True,
    ) -> VLMPlanDecision:
        if self.mode == "api":
            return self._plan_via_cloud_api(
                state=state,
                obs=obs,
                active_sweep_done=active_sweep_done,
                recovery_attempt=recovery_attempt,
                allow_active_observe=allow_active_observe,
            )
        return self._plan_via_mock_rules(
            state=state,
            active_sweep_done=active_sweep_done,
            recovery_attempt=recovery_attempt,
            allow_active_observe=allow_active_observe,
        )

    def _plan_via_mock_rules(
        self,
        state: PerceivedState,
        active_sweep_done: bool,
        recovery_attempt: int,
        allow_active_observe: bool,
    ) -> VLMPlanDecision:
        t0 = time.perf_counter()

        if state.task_visually_complete:
            return VLMPlanDecision(
                action_primitive="COMPLETE",
                reasoning="Target pillar is standing upright (<10 deg) inside emerald coaster with gripper released.",
                recommended_align_ratio=0.0,
                recommended_axial_offset=0.010,
                recommended_yaw_offset_rad=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                backend_used="mock",
            )

        # Trigger wrist active exploration if 3rd-person camera is occluded or pose confidence is low
        need_reobserve = (
            allow_active_observe
            and (not active_sweep_done)
            and (state.agentview_occluded or (not state.pose_confident) or (state.est_tilt_deg > 12.0 and state.num_fused_points < 500))
        )
        if need_reobserve:
            reason = (
                "3rd-person agentview is occluded by barrier; commanding wrist camera stereo sweep."
                if state.agentview_occluded
                else "Single-view 3D surface coverage insufficient under tilt; commanding wrist camera stereo sweep."
            )
            return VLMPlanDecision(
                action_primitive="ACTIVE_OBSERVE",
                reasoning=reason,
                recommended_align_ratio=0.0,
                recommended_axial_offset=0.010,
                recommended_yaw_offset_rad=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                backend_used="mock",
            )

        # Mild tilt on coaster -> gentle compliant nudge upright
        if state.on_target_coaster and 10.0 <= state.est_tilt_deg <= 20.0 and recovery_attempt == 0:
            return VLMPlanDecision(
                action_primitive="NUDGE_UPRIGHT",
                reasoning=f"Pillar is on coaster with mild tilt ({state.est_tilt_deg:.1f} deg); applying compliant lateral upright nudge.",
                recommended_align_ratio=0.0,
                recommended_axial_offset=0.010,
                recommended_yaw_offset_rad=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                backend_used="mock",
            )

        # Determine nominal grasp parameters (unverified heuristic when Sim-in-the-Loop is disabled)
        if state.est_tilt_deg > 65.0:
            # Toppled nearly horizontal on table: grasp slightly toward bottom half so gold cap lifts cleanly
            align_ratio = 0.0
            axial_offset = -0.008 if recovery_attempt % 2 == 0 else 0.004
            yaw_off = 0.0
        elif state.est_tilt_deg >= 10.0:
            # Leaning tilted pillar: nominal aligned grasp above support prop
            align_ratio = 0.72 if recovery_attempt == 0 else 0.84
            axial_offset = (0.013 if recovery_attempt == 0 else 0.018) * float(state.est_size_scale)
            yaw_off = 0.0 if recovery_attempt < 2 else 0.15
        else:
            align_ratio = 0.0
            axial_offset = 0.010 * float(state.est_size_scale)
            yaw_off = 0.0

        prim = "REGRASP_RECOVER" if recovery_attempt > 0 else "GRASP_UPRIGHT_PLACE"
        reason = (
            f"Recovery attempt #{recovery_attempt}: re-grasping tilted/displaced pillar (tilt={state.est_tilt_deg:.1f} deg)."
            if recovery_attempt > 0
            else f"Planning aligned grasp & upright placement (est_tilt={state.est_tilt_deg:.1f} deg, scale={state.est_size_scale:.2f}x)."
        )
        return VLMPlanDecision(
            action_primitive=prim,
            reasoning=reason,
            recommended_align_ratio=round(align_ratio, 3),
            recommended_axial_offset=round(float(axial_offset), 4),
            recommended_yaw_offset_rad=round(yaw_off, 4),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            backend_used="mock",
        )

    def _plan_via_cloud_api(
        self,
        state: PerceivedState,
        obs: Optional[Dict],
        active_sweep_done: bool,
        recovery_attempt: int,
        allow_active_observe: bool,
    ) -> VLMPlanDecision:
        t0 = time.perf_counter()
        client = self._get_openai_client()

        telemetry = {
            "agentview_occluded": state.agentview_occluded,
            "pose_confident": state.pose_confident,
            "active_sweep_done": active_sweep_done,
            "allow_active_observe": allow_active_observe,
            "recovery_attempt": recovery_attempt,
            "est_pillar_pos": [round(float(x), 4) for x in state.est_pillar_pos],
            "est_tilt_deg": state.est_tilt_deg,
            "est_size_scale": state.est_size_scale,
            "on_target_coaster": state.on_target_coaster,
            "task_visually_complete": state.task_visually_complete,
        }

        user_content = [
            {
                "type": "text",
                "text": f"Perception telemetry JSON:\n{json.dumps(telemetry, ensure_ascii=False)}\nOutput next JSON plan:",
            }
        ]
        if obs is not None and "agentview_image" in obs:
            user_content.append(
                {"type": "image_url", "image_url": {"url": self._encode_rgb_to_data_uri(obs["agentview_image"])}}
            )
        if obs is not None and "robot0_eye_in_hand_image" in obs:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self._encode_rgb_to_data_uri(obs["robot0_eye_in_hand_image"])},
                }
            )

        try:
            resp = client.chat.completions.create(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            )
            raw_text = resp.choices[0].message.content or "{}"
            match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
            parsed = json.loads(match.group(0) if match else raw_text)
            prim = str(parsed.get("action_primitive", "GRASP_UPRIGHT_PLACE")).upper()
            if not allow_active_observe and prim == "ACTIVE_OBSERVE":
                prim = "GRASP_UPRIGHT_PLACE"

            return VLMPlanDecision(
                action_primitive=prim,
                reasoning=str(parsed.get("reasoning", "Cloud VLM decision")),
                recommended_align_ratio=float(np.clip(parsed.get("recommended_align_ratio", 0.6), 0.0, 0.95)),
                recommended_axial_offset=float(np.clip(parsed.get("recommended_axial_offset", 0.01), -0.01, 0.026)),
                recommended_yaw_offset_rad=float(np.clip(parsed.get("recommended_yaw_offset_rad", 0.0), -0.5, 0.5)),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend_used=f"api:{self.model_name}",
            )
        except Exception as exc:
            # Graceful fallback to deterministic spatial rule engine if API times out
            fallback = self._plan_via_mock_rules(
                state=state,
                active_sweep_done=active_sweep_done,
                recovery_attempt=recovery_attempt,
                allow_active_observe=allow_active_observe,
            )
            fallback.backend_used = f"api_fallback({type(exc).__name__})"
            fallback.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return fallback
