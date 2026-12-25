"""
Vision-Conditioned Diffusion Policy (`Baseline-IL`) for ActiveSimLoop.

Implements Chi et al. (RSS 2023) Diffusion Policy tailored for RTX 5070 (12GB VRAM, sm_120):
    - Dual-Camera (`agentview` + `robot0_eye_in_hand`, 128x128 RGB) GroupNorm CNN +
      Spatial-Softmax 2D keypoint extractor (preserves sub-pixel object/target geometry)
    - 9D Robot Proprioception MLP (`eef_pos`, `eef_quat`, `gripper_qpos`)
    - FiLM-Conditioned 1D Residual UNet predicting 16-step OSC_POSE action chunks
    - Cosine-schedule DDPM training (`bf16` mixed precision, `batch_size=64`, VRAM < 2 GB)
      + EMA weights + 10-step deterministic DDIM inference with Receding-Horizon Action Chunking.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


@dataclass
class DiffusionPolicyConfig:
    img_size: int = 128
    proprio_dim: int = 9
    action_dim: int = 7
    pred_horizon: int = 16
    exec_horizon: int = 8
    num_train_timesteps: int = 50
    num_inference_steps: int = 10
    batch_size: int = 64
    epochs: int = 100
    lr: float = 3e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.995
    use_bf16: bool = True
    seed: int = 42


class MinMaxNormalizer:
    """Per-channel symmetric normalizer mapping data into [-1, 1] with minimum scale floor."""

    def __init__(self, min_half_range: float = 0.06):
        self.min_half_range = min_half_range
        self.center: Optional[np.ndarray] = None
        self.half_range: Optional[np.ndarray] = None

    def fit(self, data: np.ndarray) -> "MinMaxNormalizer":
         flat = data.reshape(-1, data.shape[-1]).astype(np.float32)
         d_min = flat.min(axis=0)
         d_max = flat.max(axis=0)
         self.center = 0.5 * (d_min + d_max)
         self.half_range = np.maximum(0.5 * (d_max - d_min), self.min_half_range)
         return self

    def normalize(self, x: np.ndarray) -> np.ndarray:
        assert self.center is not None and self.half_range is not None
        return np.clip((x - self.center) / self.half_range, -1.5, 1.5).astype(np.float32)

    def unnormalize(self, x_norm: np.ndarray) -> np.ndarray:
        assert self.center is not None and self.half_range is not None
        return (x_norm * self.half_range + self.center).astype(np.float32)

    def state_dict(self) -> Dict:
        return {
            "min_half_range": self.min_half_range,
            "center": self.center.tolist(),
            "half_range": self.half_range.tolist(),
        }

    def load_state_dict(self, d: Dict) -> None:
        self.min_half_range = float(d["min_half_range"])
        self.center = np.asarray(d["center"], dtype=np.float32)
        self.half_range = np.asarray(d["half_range"], dtype=np.float32)


class DemoChunkDataset(Dataset):
    """In-RAM uint8 dual-camera demonstration dataset yielding `(agent_img, wrist_img, proprio, action_chunk)`."""

    def __init__(self, hdf5_path: Path, pred_horizon: int = 16, augment: bool = True):
        self.pred_horizon = pred_horizon
        self.augment = augment

        self.episodes_agent: List[np.ndarray] = []
        self.episodes_wrist: List[np.ndarray] = []
        self.episodes_proprio: List[np.ndarray] = []
        self.episodes_actions: List[np.ndarray] = []
        self.index_map: List[Tuple[int, int]] = []

        all_proprio = []
        all_actions = []

        with h5py.File(hdf5_path, "r") as h5f:
            data_grp = h5f["data"]
            demo_keys = sorted(list(data_grp.keys()))
            for ep_idx, k in enumerate(demo_keys):
                ep = data_grp[k]
                ag = ep["agentview_rgb"][:]  # (T, H, W, 3) uint8
                wr = ep["wrist_rgb"][:]      # (T, H, W, 3) uint8
                pr = ep["proprio"][:].astype(np.float32)
                ac = ep["actions"][:].astype(np.float32)

                self.episodes_agent.append(ag)
                self.episodes_wrist.append(wr)
                self.episodes_proprio.append(pr)
                self.episodes_actions.append(ac)
                all_proprio.append(pr)
                all_actions.append(ac)

                ep_len = ac.shape[0]
                for t in range(ep_len):
                    self.index_map.append((ep_idx, t))

        self.proprio_norm = MinMaxNormalizer(min_half_range=0.04).fit(np.concatenate(all_proprio, axis=0))
        self.action_norm = MinMaxNormalizer(min_half_range=0.08).fit(np.concatenate(all_actions, axis=0))

        # Pre-normalize proprio & actions in RAM
        self.episodes_proprio = [self.proprio_norm.normalize(p) for p in self.episodes_proprio]
        self.episodes_actions = [self.action_norm.normalize(a) for a in self.episodes_actions]

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int):
        ep_idx, t = self.index_map[idx]
        ag = self.episodes_agent[ep_idx][t]  # (H, W, 3) uint8
        wr = self.episodes_wrist[ep_idx][t]
        pr = self.episodes_proprio[ep_idx][t]

        acts = self.episodes_actions[ep_idx]
        ep_len = acts.shape[0]
        end_t = t + self.pred_horizon
        if end_t <= ep_len:
            chunk = acts[t:end_t]
        else:
            valid = acts[t:ep_len]
            pad_last = np.repeat(acts[-1:], end_t - ep_len, axis=0)
            chunk = np.concatenate([valid, pad_last], axis=0)

        # Convert HWC uint8 -> CHW float32 in [0, 1]
        ag_t = torch.from_numpy(ag).permute(2, 0, 1).float().div_(255.0)
        wr_t = torch.from_numpy(wr).permute(2, 0, 1).float().div_(255.0)

        if self.augment:
            ag_t = self._random_shift(ag_t, pad=3)
            wr_t = self._random_shift(wr_t, pad=3)

        return ag_t, wr_t, torch.from_numpy(pr), torch.from_numpy(chunk)

    @staticmethod
    def _random_shift(img: torch.Tensor, pad: int = 3) -> torch.Tensor:
        _, h, w = img.shape
        padded = F.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode="replicate").squeeze(0)
        top = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        left = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        return padded[:, top : top + h, left : left + w]


class SpatialSoftmax2D(nn.Module):
    """Computes expected 2D keypoint coordinates (E[x], E[y]) + max presence activation per channel."""

    def __init__(self, height: int, width: int, temperature: float = 1.0):
        super().__init__()
        pos_x, pos_y = np.meshgrid(
            np.linspace(-1.0, 1.0, width, dtype=np.float32),
            np.linspace(-1.0, 1.0, height, dtype=np.float32),
        )
        self.register_buffer("pos_x", torch.from_numpy(pos_x.reshape(-1)))
        self.register_buffer("pos_y", torch.from_numpy(pos_y.reshape(-1)))
        self.log_temp = nn.Parameter(torch.tensor(math.log(temperature), dtype=torch.float32))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        flat = feat.view(b, c, h * w)
        temp = torch.exp(self.log_temp).clamp(0.05, 10.0)
        prob = F.softmax(flat / temp, dim=-1)
        exp_x = torch.sum(prob * self.pos_x, dim=-1)
        exp_y = torch.sum(prob * self.pos_y, dim=-1)
        presence = torch.tanh(flat.amax(dim=-1) * 0.25)
        return torch.cat([exp_x, exp_y, presence], dim=-1)  # (B, 3*C)


class CameraEncoderCNN(nn.Module):
    """GroupNorm CNN + Spatial-Softmax encoder (128x128 -> 16x16x64 -> 192D)."""

    def __init__(self, img_size: int = 128, channels: int = 64):
        super().__init__()
        feat_hw = img_size // 8
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.spatial_pool = SpatialSoftmax2D(feat_hw, feat_hw)
        self.out_dim = channels * 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_pool(self.net(x))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000.0) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class FiLMResBlock1D(nn.Module):
    """1D Temporal Residual Block modulated by FiLM (Feature-wise Linear Modulation)."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.residual = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        scale_shift = self.film(cond).unsqueeze(-1)
        scale, shift = scale_shift.chunk(2, dim=1)
        h = h * (1.0 + scale) + shift
        h = self.act(self.gn2(self.conv2(h)))
        return h + self.residual(x)


class VisionDiffusionNet(nn.Module):
    """Complete Dual-Camera + Proprioception Conditional 1D-UNet Diffusion Policy Network."""

    def __init__(self, cfg: DiffusionPolicyConfig):
        super().__init__()
        self.cfg = cfg
        self.agent_encoder = CameraEncoderCNN(cfg.img_size, channels=64)
        self.wrist_encoder = CameraEncoderCNN(cfg.img_size, channels=64)

        self.proprio_mlp = nn.Sequential(
            nn.Linear(cfg.proprio_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        raw_obs_dim = self.agent_encoder.out_dim + self.wrist_encoder.out_dim + 128
        self.obs_proj = nn.Sequential(
            nn.Linear(raw_obs_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
        )

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(128),
            nn.Linear(128, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
        )
        cond_dim = 256 + 128

        # 1D UNet over horizon T=16 -> 8 -> 4 -> 8 -> 16
        self.down1 = FiLMResBlock1D(cfg.action_dim, 128, cond_dim)
        self.downsample1 = nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1)
        self.down2 = FiLMResBlock1D(128, 256, cond_dim)
        self.downsample2 = nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1)

        self.mid1 = FiLMResBlock1D(256, 384, cond_dim)
        self.mid2 = FiLMResBlock1D(384, 256, cond_dim)

        self.upsample2 = nn.ConvTranspose1d(256, 256, kernel_size=4, stride=2, padding=1)
        self.up2 = FiLMResBlock1D(256 + 256, 128, cond_dim)
        self.upsample1 = nn.ConvTranspose1d(128, 128, kernel_size=4, stride=2, padding=1)
        self.up1 = FiLMResBlock1D(128 + 128, 128, cond_dim)

        self.final_conv = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv1d(128, cfg.action_dim, kernel_size=1),
        )

    def encode_obs(self, agent_rgb: torch.Tensor, wrist_rgb: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        f_ag = self.agent_encoder(agent_rgb)
        f_wr = self.wrist_encoder(wrist_rgb)
        f_pr = self.proprio_mlp(proprio)
        return self.obs_proj(torch.cat([f_ag, f_wr, f_pr], dim=-1))

    def denoise(self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, obs_cond: torch.Tensor) -> torch.Tensor:
        # noisy_actions: (B, T, D) -> (B, D, T)
        x = noisy_actions.transpose(1, 2)
        t_emb = self.time_mlp(timesteps)
        cond = torch.cat([obs_cond, t_emb], dim=-1)

        h1 = self.down1(x, cond)                 # (B, 128, 16)
        h2 = self.down2(self.downsample1(h1), cond)  # (B, 256, 8)
        hm = self.mid1(self.downsample2(h2), cond)   # (B, 384, 4)
        hm = self.mid2(hm, cond)                     # (B, 256, 4)

        u2 = self.up2(torch.cat([self.upsample2(hm), h2], dim=1), cond)  # (B, 128, 8)
        u1 = self.up1(torch.cat([self.upsample1(u2), h1], dim=1), cond)  # (B, 128, 16)
        out = self.final_conv(u1)                                        # (B, D, 16)
        return out.transpose(1, 2)


def make_cosine_alpha_bar(num_steps: int, s: float = 0.008) -> torch.Tensor:
    steps = num_steps + 1
    x = torch.linspace(0, num_steps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / num_steps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clamp(betas, 1e-4, 0.999)
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0).float()


class DiffusionPolicyAgent:
    """Training and Real-Time DDIM Receding-Horizon Inference Wrapper for `Baseline-IL`."""

    def __init__(self, cfg: Optional[DiffusionPolicyConfig] = None, device: str = "cuda:0"):
        self.cfg = cfg or DiffusionPolicyConfig()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        self.model = VisionDiffusionNet(self.cfg).to(self.device)
        self.ema_model = copy.deepcopy(self.model).to(self.device)
        self.ema_model.eval()

        self.alpha_bar = make_cosine_alpha_bar(self.cfg.num_train_timesteps).to(self.device)
        self.proprio_norm = MinMaxNormalizer(min_half_range=0.04)
        self.action_norm = MinMaxNormalizer(min_half_range=0.08)
        self._action_queue: deque = deque()

    @torch.no_grad()
    def _update_ema(self) -> None:
        decay = self.cfg.ema_decay
        for p_ema, p in zip(self.ema_model.parameters(), self.model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def train_from_hdf5(self, hdf5_path: Path, save_ckpt: Path) -> Dict:
        dataset = DemoChunkDataset(hdf5_path, pred_horizon=self.cfg.pred_horizon, augment=True)
        self.proprio_norm = dataset.proprio_norm
        self.action_norm = dataset.action_norm

        loader = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=0,  # Windows native safe & fast since dataset is already in RAM
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        total_steps = max(1, len(loader) * self.cfg.epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        amp_enabled = bool(self.cfg.use_bf16 and self.device.type == "cuda")
        loss_history: List[float] = []
        t0 = time.perf_counter()

        self.model.train()
        for epoch in range(1, self.cfg.epochs + 1):
            epoch_losses = []
            for ag_t, wr_t, pr_t, act_chunk in loader:
                ag_t = ag_t.to(self.device, non_blocking=True)
                wr_t = wr_t.to(self.device, non_blocking=True)
                pr_t = pr_t.to(self.device, non_blocking=True)
                act_chunk = act_chunk.to(self.device, non_blocking=True)

                bsz = act_chunk.shape[0]
                t_idx = torch.randint(0, self.cfg.num_train_timesteps, (bsz,), device=self.device)
                noise = torch.randn_like(act_chunk)

                ab = self.alpha_bar[t_idx].view(bsz, 1, 1)
                noisy_act = torch.sqrt(ab) * act_chunk + torch.sqrt(1.0 - ab) * noise

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
                    obs_cond = self.model.encode_obs(ag_t, wr_t, pr_t)
                    pred_noise = self.model.denoise(noisy_act, t_idx, obs_cond)
                    loss = F.mse_loss(pred_noise, noise)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                self._update_ema()

                epoch_losses.append(float(loss.item()))

            mean_loss = float(np.mean(epoch_losses))
            loss_history.append(round(mean_loss, 6))
            if epoch == 1 or epoch % 20 == 0 or epoch == self.cfg.epochs:
                vram_mb = (
                    torch.cuda.max_memory_allocated(self.device) / (1024**2)
                    if self.device.type == "cuda"
                    else 0.0
                )
                print(
                    f"[DiffusionPolicy] Epoch {epoch:3d}/{self.cfg.epochs} | "
                    f"loss={mean_loss:.5f} | peak_VRAM={vram_mb:.1f} MB | "
                    f"elapsed={time.perf_counter() - t0:.1f}s"
                )

        train_sec = time.perf_counter() - t0
        peak_alloc_mb = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**2), 2)
            if self.device.type == "cuda"
            else 0.0
        )
        peak_reserved_mb = (
            round(torch.cuda.max_memory_reserved(self.device) / (1024**2), 2)
            if self.device.type == "cuda"
            else 0.0
        )

        self.save(save_ckpt)
        num_params = sum(p.numel() for p in self.model.parameters())

        return {
            "num_parameters": int(num_params),
            "dataset_transitions": len(dataset),
            "epochs": self.cfg.epochs,
            "batch_size": self.cfg.batch_size,
            "mixed_precision": "bf16" if amp_enabled else "fp32",
            "initial_loss": loss_history[0],
            "final_loss": loss_history[-1],
            "loss_curve_every_10_epochs": loss_history[::10] + ([loss_history[-1]] if self.cfg.epochs % 10 != 0 else []),
            "peak_allocated_vram_mb": peak_alloc_mb,
            "peak_reserved_vram_mb": peak_reserved_mb,
            "vram_under_6gb_guard": bool(peak_reserved_mb < 6144.0),
            "train_time_sec": round(train_sec, 2),
            "checkpoint_path": str(save_ckpt),
        }

    def reset_rollout(self) -> None:
        self._action_queue.clear()

    @torch.no_grad()
    def predict_action(self, obs: Dict) -> Tuple[np.ndarray, float]:
        """
        Return next 7D OSC_POSE action using Receding-Horizon Action Chunking + 10-step DDIM.
        Also returns `inference_latency_ms` (non-zero on chunk planning steps, ~0 on queue steps).
        """
        if len(self._action_queue) > 0:
            return self._action_queue.popleft(), 0.0

        t0 = time.perf_counter()
        ag_img = np.asarray(obs["agentview_image"], dtype=np.uint8)
        wr_img = np.asarray(obs["robot0_eye_in_hand_image"], dtype=np.uint8)

        # Resize cleanly if eval environment renders at higher resolution (e.g. 256 or 720 for video)
        if ag_img.shape[0] != self.cfg.img_size or ag_img.shape[1] != self.cfg.img_size:
            import cv2

            ag_img = cv2.resize(ag_img, (self.cfg.img_size, self.cfg.img_size), interpolation=cv2.INTER_AREA)
            wr_img = cv2.resize(wr_img, (self.cfg.img_size, self.cfg.img_size), interpolation=cv2.INTER_AREA)

        proprio_raw = np.concatenate(
            [
                np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
                np.asarray(obs["robot0_eef_quat"], dtype=np.float32),
                np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
            ],
            axis=0,
        )
        proprio_n = self.proprio_norm.normalize(proprio_raw)

        ag_t = torch.from_numpy(ag_img).permute(2, 0, 1).unsqueeze(0).to(self.device).float().div_(255.0)
        wr_t = torch.from_numpy(wr_img).permute(2, 0, 1).unsqueeze(0).to(self.device).float().div_(255.0)
        pr_t = torch.from_numpy(proprio_n).unsqueeze(0).to(self.device)

        amp_enabled = bool(self.cfg.use_bf16 and self.device.type == "cuda")
        with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
            obs_cond = self.ema_model.encode_obs(ag_t, wr_t, pr_t)
            x = torch.randn((1, self.cfg.pred_horizon, self.cfg.action_dim), device=self.device)

            # Deterministic 10-step DDIM schedule
            step_indices = torch.linspace(
                self.cfg.num_train_timesteps - 1,
                0,
                self.cfg.num_inference_steps,
                device=self.device,
            ).long()

            for i, k in enumerate(step_indices):
                k_batch = k.view(1)
                eps = self.ema_model.denoise(x, k_batch, obs_cond)
                ab_k = self.alpha_bar[k]
                x0_pred = ((x - torch.sqrt(1.0 - ab_k) * eps) / torch.sqrt(ab_k)).clamp(-1.5, 1.5)

                if i < len(step_indices) - 1:
                    k_prev = step_indices[i + 1]
                    ab_prev = self.alpha_bar[k_prev]
                    x = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1.0 - ab_prev) * eps
                else:
                    x = x0_pred

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        chunk_norm = x.squeeze(0).float().cpu().numpy()
        chunk_actions = np.clip(self.action_norm.unnormalize(chunk_norm), -1.0, 1.0)
        # Discretize gripper command cleanly around threshold 0.0
        chunk_actions[:, 6] = np.where(chunk_actions[:, 6] >= 0.0, 1.0, -1.0)

        for step_idx in range(self.cfg.exec_horizon):
            self._action_queue.append(chunk_actions[step_idx].astype(np.float64))

        return self._action_queue.popleft(), infer_ms

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cfg": self.cfg.__dict__,
            "ema_state_dict": self.ema_model.state_dict(),
            "model_state_dict": self.model.state_dict(),
            "proprio_norm": self.proprio_norm.state_dict(),
            "action_norm": self.action_norm.state_dict(),
        }
        torch.save(payload, path)

    def load(self, path: Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.cfg = DiffusionPolicyConfig(**payload["cfg"])
        self.model = VisionDiffusionNet(self.cfg).to(self.device)
        self.ema_model = VisionDiffusionNet(self.cfg).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        self.ema_model.load_state_dict(payload["ema_state_dict"])
        self.ema_model.eval()
        self.alpha_bar = make_cosine_alpha_bar(self.cfg.num_train_timesteps).to(self.device)
        self.proprio_norm.load_state_dict(payload["proprio_norm"])
        self.action_norm.load_state_dict(payload["action_norm"])
        self.reset_rollout()
