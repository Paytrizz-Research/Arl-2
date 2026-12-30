"""Hybrid Colab G4 / A100 / Laptop RTX 4060 trainer CLI for Arl-2.

Examples:
  # Stage A Pretraining on Colab G4 (96 GB):
  python scripts/train_v2.py --config configs/arl2_pro_colab_g4.yaml --data-dirs data/v2_eval data/v2_puzzles data/v2_games --out-dir checkpoints/arl2_pro --micro-batch 2048 --compile --drive-sync-dir /content/drive/MyDrive/Arl2_Colab/ckpt

  # Seamless resume on Colab A100 (40 GB) or Laptop RTX 4060 (8 GB) with exact same effective batch:
  python scripts/train_v2.py --config configs/arl2_pro_colab_g4.yaml --data-dirs data/v2_eval data/v2_puzzles data/v2_games --out-dir checkpoints/arl2_pro --micro-batch 64 --resume checkpoints/arl2_pro/latest.pt

  # Stage B High-Depth Annealing (depth>=28, puzzle_elo>=1800):
  python scripts/train_v2.py --config configs/arl2_pro_colab_g4.yaml --data-dirs data/v2_eval data/v2_puzzles --out-dir checkpoints/arl2_pro_anneal --stage annealing --init-from checkpoints/arl2_pro/best.pt --micro-batch 1024
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.data import Arl2ShardDataset  # noqa: E402
from arl_chess2.models import build_model  # noqa: E402
from arl_chess2.train import Arl2Trainer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Arl-2 Looped Chessformer Trainer (Colab/Laptop Hybrid)")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--data-dirs", nargs="+", required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--stage", choices=["pretrain", "annealing"], default="pretrain")
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--effective-batch", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--init-from", type=str, default=None)
    p.add_argument("--drive-sync-dir", type=str, default=None)
    p.add_argument("--hf-sync-repo", type=str, default=None, help="Private HF repo ID (e.g. org/private-workspace).")
    p.add_argument("--hf-sync-subdir", type=str, default=None, help="Remote subdir in HF repo (default: checkpoints/<out_dir_name>).")
    p.add_argument("--hf-repo-type", type=str, default="dataset", choices=["dataset", "model"])
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    m_cfg = cfg.get("model", {})
    d_cfg = cfg.get("data", {})
    t_cfg = cfg.get("training", {})

    preset = m_cfg.get("preset", "arl2_pro")
    model = build_model(preset)

    if args.stage == "annealing":
        sb = d_cfg.get("stage_b_annealing", {})
        min_depth = int(sb.get("eval_min_depth", 28))
        min_puz_elo = int(sb.get("puzzle_min_rating", 1800))
    else:
        sa = d_cfg.get("stage_a", {})
        min_depth = int(sa.get("eval_min_depth", d_cfg.get("eval_min_depth", 0)))
        min_puz_elo = int(sa.get("puzzle_min_rating", d_cfg.get("puzzle_min_rating", 0)))

    train_ds = Arl2ShardDataset(
        args.data_dirs,
        split="train",
        min_eval_depth=min_depth,
        min_puzzle_elo=min_puz_elo,
        seed=args.seed,
    )
    try:
        val_ds = Arl2ShardDataset(
            args.data_dirs,
            split="val",
            min_eval_depth=min_depth,
            min_puzzle_elo=min_puz_elo,
            seed=args.seed,
        )
    except FileNotFoundError:
        val_ds = None

    cfg_bsz = int(t_cfg.get("batch_size", 128))
    cfg_accum = int(t_cfg.get("grad_accum", 1))
    effective_batch = int(args.effective_batch or (cfg_bsz * cfg_accum))
    micro_batch = int(args.micro_batch or cfg_bsz)
    epochs = int(args.epochs or t_cfg.get("epochs_stage_a", 1))

    if args.compile:
        use_compile = True
    elif args.no_compile:
        use_compile = False
    else:
        use_compile = bool(t_cfg.get("compile", False))

    muon_lr = float(t_cfg.get("muon_lr", 0.02))
    adam_lr = float(t_cfg.get("adam_lr", 3e-4))
    if args.stage == "annealing":
        muon_lr *= 0.35
        adam_lr *= 0.35

    hf_subdir = args.hf_sync_subdir or f"checkpoints/{Path(args.out_dir).name}"
    trainer = Arl2Trainer(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        out_dir=args.out_dir,
        effective_batch_size=effective_batch,
        micro_batch_size=micro_batch,
        epochs=epochs,
        stage=args.stage,
        muon_lr=muon_lr,
        adam_lr=adam_lr,
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(t_cfg.get("warmup_ratio", 0.03)),
        decay_ratio=float(t_cfg.get("decay_ratio", 0.15)),
        train_loop_choices=m_cfg.get("train_loop_choices", [1, 2, 3, 4]),
        val_loops=int(m_cfg.get("default_loops", 2)),
        loss_weights=t_cfg.get("loss_weights"),
        precision=str(t_cfg.get("precision", "bf16")),
        use_compile=use_compile,
        save_every_steps=int(t_cfg.get("save_every_steps", 2000)),
        save_every_minutes=float(t_cfg.get("save_every_minutes", 20.0)),
        max_steps=args.max_steps,
        drive_sync_dir=args.drive_sync_dir,
        hf_sync_repo=args.hf_sync_repo,
        hf_sync_subdir=hf_subdir,
        hf_repo_type=args.hf_repo_type,
        device=args.device,
        seed=args.seed,
    )

    if args.resume:
        trainer.resume_from(args.resume)
    elif args.init_from:
        trainer.load_weights_only(args.init_from)

    summary = trainer.train()
    print(f"[Done] {summary}", flush=True)


if __name__ == "__main__":
    main()
