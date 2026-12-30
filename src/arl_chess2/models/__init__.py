"""Model definitions for Arl-2 (Adaptive Latent-Depth Looped Chessformer)."""

from .looped_chessformer import (
    MODEL_PRESETS,
    LoopedChessformer,
    LoopedChessformerConfig,
    build_model,
)

__all__ = [
    "MODEL_PRESETS",
    "LoopedChessformer",
    "LoopedChessformerConfig",
    "build_model",
]
