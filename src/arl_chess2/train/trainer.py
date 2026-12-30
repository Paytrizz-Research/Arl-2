"""Seamless hybrid trainer for Arl-2 (Colab G4 <-> Colab A100 <-> Laptop RTX 4060).

Features:
  - Fixed global `effective_batch_size` with dynamic `grad_accum` derived from local `micro_batch`.
  - Lossless cross-hardware atomic checkpoint/resume (strips/handles torch.compile `_orig_mod.` prefix).
  - Full RNG state restoration (Python, NumPy, Torch CPU, Torch CUDA).
  - Randomized recurrent depth per optimizer step (synchronized across grad_accum micro-steps).
  - Muon + AdamW hybrid optimizer with WSD schedule (or cosine decay for Stage B Annealing).
  - EMA shadow model + optional atomic mirror to Google Drive (`drive_sync_dir`).
  - Graceful SIGINT save.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..data.dataset import Arl2ShardDataset
from ..encoding.board import unpack_batch_v2_to_tensor_gpu
from ..models.looped_chessformer import LoopedChessformer, LoopedChessformerConfig
from .losses import Arl2MultiTaskLoss
from .optim import build_muon_adamw_optimizer, get_wsd_lr_multiplier


def _strip_compile_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        (k[10:] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_copy(src: Path, dst_dir: Path) -> None:
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception as exc:
        print(f"[Sync] Warning: failed mirroring {src.name} to {dst_dir}: {exc}", flush=True)


def _hf_upload_file(src: Path, repo_id: str, subdir: str, repo_type: str = "dataset") -> None:
    """Best-effort upload to a private Hugging Face repo; never crashes training."""
    try:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        api = HfApi(token=token)
        clean_sub = subdir.strip("/")
        path_in_repo = f"{clean_sub}/{src.name}" if clean_sub else src.name
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
        )
        print(f"[HF-Sync] Uploaded {path_in_repo} -> {repo_id}", flush=True)
    except Exception as exc:
        print(f"[HF-Sync] Warning: failed uploading {src.name} to {repo_id}: {exc}", flush=True)


def _batch_targets_to_device(batch: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "move1": torch.from_numpy(batch["move1"].copy()).to(device, non_blocking=True),
        "move2": torch.from_numpy(batch["move2"].copy()).to(device, non_blocking=True),
        "move3": torch.from_numpy(batch["move3"].copy()).to(device, non_blocking=True),
        "reply_move": torch.from_numpy(batch["reply_move"].copy()).to(device, non_blocking=True),
        "p1": torch.from_numpy(batch["p1"].copy()).to(device, non_blocking=True),
        "p2": torch.from_numpy(batch["p2"].copy()).to(device, non_blocking=True),
        "p3": torch.from_numpy(batch["p3"].copy()).to(device, non_blocking=True),
        "wdl": torch.from_numpy((batch["wdl"].astype(np.float32) / 255.0).copy()).to(device, non_blocking=True),
        "cp_i16": torch.from_numpy(batch["cp_i16"].copy()).to(device, non_blocking=True),
        "moves_left": torch.from_numpy(batch["moves_left"].copy()).to(device, non_blocking=True),
    }


def _get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        except Exception:
            pass


class Arl2Trainer:
    def __init__(
        self,
        *,
        model: LoopedChessformer,
        train_ds: Arl2ShardDataset,
        val_ds: Arl2ShardDataset | None,
        out_dir: str | Path,
        effective_batch_size: int = 2048,
        micro_batch_size: int = 128,
        epochs: int = 2,
        stage: str = "pretrain",
        muon_lr: float = 0.02,
        adam_lr: float = 3e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.03,
        decay_ratio: float = 0.15,
        ema_decay: float = 0.999,
        grad_clip: float = 1.0,
        train_loop_choices: list[int] | None = None,
        val_loops: int = 2,
        loss_weights: dict[str, float] | None = None,
        precision: str = "bf16",
        use_compile: bool = False,
        save_every_steps: int = 500,
        save_every_minutes: float = 10.0,
        log_every_steps: int = 20,
        max_steps: int | None = None,
        max_val_batches: int = 64,
        drive_sync_dir: str | Path | None = None,
        hf_sync_repo: str | None = None,
        hf_sync_subdir: str = "checkpoints/arl2_pro",
        hf_repo_type: str = "dataset",
        device: str | None = None,
        seed: int = 42,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.precision = precision.lower()
        self.use_bf16 = (
            self.precision == "bf16"
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )

        self.raw_model: LoopedChessformer = model.to(self.device)
        self.ema_model: LoopedChessformer = copy.deepcopy(self.raw_model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

        self.use_compile = bool(use_compile and self.device.type == "cuda")
        self.model: nn.Module = torch.compile(self.raw_model) if self.use_compile else self.raw_model

        self.train_ds = train_ds
        self.val_ds = val_ds
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.drive_sync_dir = Path(drive_sync_dir) if drive_sync_dir else None
        self.hf_sync_repo = hf_sync_repo.strip() if hf_sync_repo else None
        self.hf_sync_subdir = hf_sync_subdir.strip("/")
        self.hf_repo_type = hf_repo_type

        self.effective_batch_size = int(effective_batch_size)
        self.micro_batch_size = max(1, min(int(micro_batch_size), self.effective_batch_size))
        self.grad_accum = max(1, self.effective_batch_size // self.micro_batch_size)
        self.epochs = max(1, int(epochs))
        self.stage = stage.lower()
        self.muon_lr = float(muon_lr)
        self.adam_lr = float(adam_lr)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.decay_ratio = float(decay_ratio)
        self.ema_decay = float(ema_decay)
        self.grad_clip = float(grad_clip)
        self.train_loop_choices = list(train_loop_choices or [1, 2, 3, 4])
        self.val_loops = int(val_loops)
        self.save_every_steps = max(1, int(save_every_steps))
        self.save_every_minutes = float(save_every_minutes)
        self.log_every_steps = max(1, int(log_every_steps))
        self.max_steps = max_steps
        self.max_val_batches = int(max_val_batches)
        self.seed = int(seed)

        lw = loss_weights or {}
        self.criterion = Arl2MultiTaskLoss(
            policy_weight=float(lw.get("policy", 1.0)),
            reply_weight=float(lw.get("reply", 0.25)),
            wdl_weight=float(lw.get("wdl", 0.75)),
            hl_weight=float(lw.get("hl_gauss", 0.75)),
            uncertainty_weight=float(lw.get("uncertainty", 0.20)),
            mlh_weight=float(lw.get("mlh", 0.05)),
        )

        self.muon_opt, self.adam_opt = build_muon_adamw_optimizer(
            self.raw_model,
            muon_lr=self.muon_lr,
            adam_lr=self.adam_lr,
            weight_decay=self.weight_decay,
        )

        self.epoch = 0
        self.global_step = 0
        self.resume_shard_idx = 0
        self.best_val_loss = float("inf")
        self._stop_requested = False

        est_samples = max(1, self.train_ds.estimate_total_samples())
        steps_per_epoch = max(1, math.ceil(est_samples / (self.micro_batch_size * self.grad_accum)))
        self.total_steps = max(1, steps_per_epoch * self.epochs)
        if self.max_steps is not None:
            self.total_steps = min(self.total_steps, max(1, int(self.max_steps)))

        self._rng = random.Random(self.seed)

    def _lr_mult(self, step: int) -> float:
        if self.stage == "annealing":
            # Pure cosine decay from peak down to 1% for Stage B high-depth annealing
            t = min(1.0, float(step) / float(max(1, self.total_steps - 1)))
            return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * t))
        return get_wsd_lr_multiplier(
            step,
            self.total_steps,
            warmup_ratio=self.warmup_ratio,
            decay_ratio=self.decay_ratio,
            min_ratio=0.02,
        )

    def _update_ema(self) -> None:
        d = self.ema_decay
        with torch.no_grad():
            for p_ema, p_raw in zip(self.ema_model.parameters(), self.raw_model.parameters()):
                p_ema.mul_(d).add_(p_raw, alpha=1.0 - d)
            for b_ema, b_raw in zip(self.ema_model.buffers(), self.raw_model.buffers()):
                b_ema.copy_(b_raw)

    def _append_metric(self, record: dict[str, Any]) -> None:
        path = self.out_dir / "metrics.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def save_checkpoint(self, filename: str = "latest.pt", *, shard_idx: int = 0) -> Path:
        ckpt_path = self.out_dir / filename
        payload = {
            "model_config": self.raw_model.cfg.__dict__,
            "model_state_dict": _strip_compile_prefix(self.raw_model.state_dict()),
            "ema_state_dict": _strip_compile_prefix(self.ema_model.state_dict()),
            "muon_state_dict": self.muon_opt.state_dict(),
            "adam_state_dict": self.adam_opt.state_dict(),
            "epoch": self.epoch,
            "global_step": self.global_step,
            "shard_idx": shard_idx,
            "best_val_loss": self.best_val_loss,
            "effective_batch_size": self.effective_batch_size,
            "stage": self.stage,
            "rng_state": _get_rng_state(),
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _atomic_torch_save(payload, ckpt_path)
        metrics_path = self.out_dir / "metrics.jsonl"
        if self.drive_sync_dir is not None:
            _atomic_copy(ckpt_path, self.drive_sync_dir)
            if metrics_path.exists():
                _atomic_copy(metrics_path, self.drive_sync_dir)
        if self.hf_sync_repo is not None:
            _hf_upload_file(ckpt_path, self.hf_sync_repo, self.hf_sync_subdir, repo_type=self.hf_repo_type)
            if metrics_path.exists():
                _hf_upload_file(metrics_path, self.hf_sync_repo, self.hf_sync_subdir, repo_type=self.hf_repo_type)
        return ckpt_path

    def load_weights_only(self, ckpt_path: str | Path) -> None:
        """Load EMA (preferred) or raw weights for Stage B annealing / fine-tuning."""
        p = Path(ckpt_path)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        sd = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
        sd = _strip_compile_prefix(sd)
        self.raw_model.load_state_dict(sd, strict=True)
        self.ema_model.load_state_dict(sd, strict=True)
        print(f"[Trainer] Initialized weights from {p} (stage={self.stage})", flush=True)

    def resume_from(self, ckpt_path: str | Path) -> None:
        p = Path(ckpt_path)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        self.raw_model.load_state_dict(_strip_compile_prefix(ckpt["model_state_dict"]), strict=True)
        if "ema_state_dict" in ckpt:
            self.ema_model.load_state_dict(_strip_compile_prefix(ckpt["ema_state_dict"]), strict=True)
        if "muon_state_dict" in ckpt:
            self.muon_opt.load_state_dict(ckpt["muon_state_dict"])
        if "adam_state_dict" in ckpt:
            self.adam_opt.load_state_dict(ckpt["adam_state_dict"])
        self.epoch = int(ckpt.get("epoch", 0))
        self.global_step = int(ckpt.get("global_step", 0))
        self.resume_shard_idx = int(ckpt.get("shard_idx", 0))
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        _set_rng_state(ckpt.get("rng_state"))
        print(
            f"[Trainer] Resumed {p} | epoch={self.epoch} | step={self.global_step} | "
            f"shard_idx={self.resume_shard_idx} | best_val={self.best_val_loss:.4f} | "
            f"local micro_batch={self.micro_batch_size} x grad_accum={self.grad_accum} = {self.micro_batch_size * self.grad_accum}",
            flush=True,
        )

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        if self.val_ds is None:
            return {}
        self.ema_model.eval()
        sums: dict[str, float] = {}
        n_batches = 0
        for _, batch in self.val_ds.iter_batches(self.micro_batch_size, epoch=0, shuffle=False, drop_last=False):
            xb = unpack_batch_v2_to_tensor_gpu(batch, device=self.device, dtype=torch.float32)
            tgt = _batch_targets_to_device(batch, self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                outs = self.ema_model(xb, num_loops=self.val_loops, compute_aux=True)
                _, metrics = self.criterion(outs, tgt)
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + v
            n_batches += 1
            if n_batches >= self.max_val_batches:
                break
        if n_batches == 0:
            return {}
        return {f"val_{k}": v / n_batches for k, v in sums.items()}

    def train(self) -> dict[str, Any]:
        prev_handler = signal.getsignal(signal.SIGINT)

        def _handle_sigint(_sig, _frame) -> None:
            self._stop_requested = True
            print("\n[Trainer] SIGINT received! Saving atomic checkpoint safely...", flush=True)

        signal.signal(signal.SIGINT, _handle_sigint)
        t_start = time.monotonic()
        last_save_t = t_start
        last_shard_idx = self.resume_shard_idx
        last_metrics: dict[str, float] = {}

        print(
            f"[Trainer] Starting Arl-2 ({self.raw_model.cfg.name}, {self.raw_model.count_parameters()/1e6:.2f}M params) | "
            f"stage={self.stage} | device={self.device} | bf16={self.use_bf16} | compile={self.use_compile} | "
            f"micro={self.micro_batch_size} x accum={self.grad_accum} = eff {self.micro_batch_size*self.grad_accum} | "
            f"loops={self.train_loop_choices} | est_total_steps={self.total_steps}",
            flush=True,
        )

        try:
            for ep in range(self.epoch, self.epochs):
                if self._stop_requested:
                    break
                self.epoch = ep
                self.model.train()
                start_s = self.resume_shard_idx if ep == self.epoch else 0
                self.resume_shard_idx = 0

                self.muon_opt.zero_grad(set_to_none=True)
                self.adam_opt.zero_grad(set_to_none=True)
                accum_count = 0
                step_t0 = time.monotonic()
                samples_seen_log = 0
                active_loops = self._rng.choice(self.train_loop_choices)

                for s_idx, batch in self.train_ds.iter_batches(
                    self.micro_batch_size,
                    epoch=ep,
                    start_shard_idx=start_s,
                    shuffle=True,
                    drop_last=False,
                ):
                    if self._stop_requested:
                        break
                    last_shard_idx = s_idx
                    xb = unpack_batch_v2_to_tensor_gpu(batch, device=self.device, dtype=torch.float32)
                    tgt = _batch_targets_to_device(batch, self.device)
                    samples_seen_log += int(batch.shape[0])

                    with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                        outs = self.model(xb, num_loops=active_loops, compute_aux=True)
                        loss, metrics = self.criterion(outs, tgt)
                        scaled_loss = loss / float(self.grad_accum)

                    scaled_loss.backward()
                    accum_count += 1
                    last_metrics = metrics

                    if accum_count >= self.grad_accum:
                        mult = self._lr_mult(self.global_step)
                        for g in self.muon_opt.param_groups:
                            g["lr"] = self.muon_lr * mult
                        for g in self.adam_opt.param_groups:
                            g["lr"] = self.adam_lr * mult

                        torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.grad_clip)
                        self.muon_opt.step()
                        self.adam_opt.step()
                        self.muon_opt.zero_grad(set_to_none=True)
                        self.adam_opt.zero_grad(set_to_none=True)
                        self._update_ema()

                        self.global_step += 1
                        accum_count = 0
                        active_loops = self._rng.choice(self.train_loop_choices)

                        if self.global_step % self.log_every_steps == 0 or self.global_step == 1:
                            dt = max(1e-3, time.monotonic() - step_t0)
                            pos_s = samples_seen_log / dt
                            log_rec = {
                                "type": "train",
                                "epoch": self.epoch,
                                "step": self.global_step,
                                "lr_mult": round(mult, 4),
                                "pos_per_sec": round(pos_s, 1),
                                "loops": active_loops,
                                **{k: round(v, 4) for k, v in metrics.items()},
                            }
                            self._append_metric(log_rec)
                            print(
                                f"[ep {self.epoch} | step {self.global_step}/{self.total_steps}] "
                                f"loss={metrics['loss']:.4f} pol={metrics['policy_loss']:.3f} "
                                f"rep={metrics['reply_loss']:.3f} hl={metrics['hl_loss']:.3f} "
                                f"top1={metrics['top1_acc']*100:.1f}% | {pos_s:.0f} pos/s | lr_m={mult:.3f}",
                                flush=True,
                            )
                            step_t0 = time.monotonic()
                            samples_seen_log = 0

                        now = time.monotonic()
                        if (
                            self.global_step % self.save_every_steps == 0
                            or (now - last_save_t) >= self.save_every_minutes * 60.0
                        ):
                            self.save_checkpoint("latest.pt", shard_idx=last_shard_idx)
                            last_save_t = now

                        if self.max_steps is not None and self.global_step >= self.max_steps:
                            break

                # Flush tail accumulated gradients if present
                if accum_count > 0 and not self._stop_requested:
                    mult = self._lr_mult(self.global_step)
                    for g in self.muon_opt.param_groups:
                        g["lr"] = self.muon_lr * mult
                    for g in self.adam_opt.param_groups:
                        g["lr"] = self.adam_lr * mult
                    torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.grad_clip)
                    self.muon_opt.step()
                    self.adam_opt.step()
                    self.muon_opt.zero_grad(set_to_none=True)
                    self.adam_opt.zero_grad(set_to_none=True)
                    self._update_ema()
                    self.global_step += 1

                if self._stop_requested:
                    break

                val_metrics = self.evaluate()
                if val_metrics:
                    self._append_metric({"type": "val", "epoch": self.epoch, "step": self.global_step, **val_metrics})
                    vloss = val_metrics["val_loss"]
                    print(
                        f"[VAL ep {self.epoch} | step {self.global_step}] "
                        f"val_loss={vloss:.4f} val_pol={val_metrics.get('val_policy_loss', 0):.4f} "
                        f"val_hl={val_metrics.get('val_hl_loss', 0):.4f} "
                        f"val_top1={val_metrics.get('val_top1_acc', 0)*100:.2f}%",
                        flush=True,
                    )
                    if vloss < self.best_val_loss:
                        self.best_val_loss = vloss
                        self.save_checkpoint("best.pt", shard_idx=0)
                        print(f"[Trainer] New best checkpoint saved (val_loss={vloss:.4f})!", flush=True)

                self.save_checkpoint("latest.pt", shard_idx=0)
                last_save_t = time.monotonic()

                if self.max_steps is not None and self.global_step >= self.max_steps:
                    break
        finally:
            self.save_checkpoint("latest.pt", shard_idx=last_shard_idx)
            signal.signal(signal.SIGINT, prev_handler)

        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "last_metrics": last_metrics,
            "stopped": self._stop_requested,
        }
