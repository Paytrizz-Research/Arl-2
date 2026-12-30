"""Python wrapper for native Rust Hybrid MCTS v2 (``arl2_mcts_rs``) for Arl-2.

PayTrizz Research (https://paytrizz.com)
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
import torch.nn.functional as F

from ..encoding.board import INPUT_CHANNELS
from ..encoding.moves import decode_move, legal_move_mask
from ..models import LoopedChessformerConfig, build_model

try:
    from arl2_mcts_rs import Arl2MCTSEngine, pack_fen_raw60_debug, solve_mate_debug  # type: ignore[import-not-found]

    RUST_MCTS_V2_AVAILABLE = True
except ImportError:
    Arl2MCTSEngine = None  # type: ignore[assignment,misc]
    pack_fen_raw60_debug = None  # type: ignore[assignment]
    solve_mate_debug = None  # type: ignore[assignment]
    RUST_MCTS_V2_AVAILABLE = False

try:
    import chess.syzygy

    SYZYGY_AVAILABLE = True
except ImportError:
    SYZYGY_AVAILABLE = False


# Cached device constants for zero-overhead GPU bitwise unpack
_BIT_SHIFTS: dict[torch.device, torch.Tensor] = {}
_BYTE_SHIFTS: dict[torch.device, torch.Tensor] = {}
_SQ_IDX: dict[torch.device, torch.Tensor] = {}
_PIECE_VALS: dict[torch.device, torch.Tensor] = {}
_CASTLE_BITS: dict[torch.device, torch.Tensor] = {}


def _ensure_device_consts(dev: torch.device) -> None:
    if dev not in _BIT_SHIFTS:
        _BIT_SHIFTS[dev] = torch.arange(64, dtype=torch.int64, device=dev).view(1, 64)
        _BYTE_SHIFTS[dev] = (torch.arange(8, dtype=torch.int64, device=dev) * 8).view(1, 8)
        _SQ_IDX[dev] = torch.arange(64, dtype=torch.int64, device=dev).view(1, 64)
        _PIECE_VALS[dev] = torch.arange(1, 13, dtype=torch.uint8, device=dev).view(1, 12, 1)
        _CASTLE_BITS[dev] = (1 << torch.arange(4, dtype=torch.uint8, device=dev)).view(1, 4, 1)


def _unpack_raw60_tensor_gpu(
    raw: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """CUDA-Graph-safe pure device bitwise unpack: ``(B, 60)`` uint8 -> ``(B, 24, 8, 8)``."""
    dev = raw.device
    _ensure_device_consts(dev)
    bit_shifts = _BIT_SHIFTS[dev]
    byte_shifts = _BYTE_SHIFTS[dev]
    sq_idx = _SQ_IDX[dev]
    piece_vals = _PIECE_VALS[dev]
    castle_bits = _CASTLE_BITS[dev]

    bsz = raw.shape[0]
    pieces_b = raw[:, 0:32]

    def _decode_bb(slice_b: torch.Tensor) -> torch.Tensor:
        val = (slice_b.to(torch.int64) << byte_shifts).sum(dim=1, keepdim=True)
        return ((val >> bit_shifts) & 1).to(dtype)

    own_atk_plane = _decode_bb(raw[:, 32:40])
    opp_atk_plane = _decode_bb(raw[:, 40:48])
    pinned_plane = _decode_bb(raw[:, 48:56])

    castle_b = raw[:, 56]
    ep_b = raw[:, 57]
    rule50_b = raw[:, 58]
    flags_b = raw[:, 59]

    nibbles = torch.empty((bsz, 64), dtype=torch.uint8, device=dev)
    nibbles[:, 0::2] = pieces_b & 0x0F
    nibbles[:, 1::2] = (pieces_b >> 4) & 0x0F

    out = torch.empty((bsz, INPUT_CHANNELS, 64), dtype=dtype, device=dev)
    out[:, 0:12, :] = (nibbles.unsqueeze(1) == piece_vals).to(dtype)
    out[:, 12:16, :] = ((castle_b.view(bsz, 1, 1) & castle_bits) != 0).to(dtype)
    out[:, 16, :] = (ep_b.to(torch.int64).unsqueeze(1) == sq_idx).to(dtype)
    out[:, 17, :] = (rule50_b.to(torch.float32) / 100.0).to(dtype).unsqueeze(1)
    out[:, 18, :] = ((flags_b & 0x03).to(torch.float32) / 2.0).to(dtype).unsqueeze(1)
    out[:, 19, :] = 1.0
    out[:, 20, :] = ((flags_b & 0x04) != 0).to(dtype).unsqueeze(1)
    out[:, 21, :] = own_atk_plane
    out[:, 22, :] = opp_atk_plane
    out[:, 23, :] = pinned_plane
    return out.view(bsz, INPUT_CHANNELS, 8, 8)


def unpack_raw60_to_tensor_24ch_gpu(
    raw60: np.ndarray,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Pure vectorized GPU/CPU unpack of ``(B, 60)`` uint8 -> ``(B, 24, 8, 8)`` float32.

    Zero Python board loops: matches ``board_to_tensor_24ch`` bit-for-bit.
    """
    dev = torch.device(device)
    _ensure_device_consts(dev)
    arr = np.ascontiguousarray(raw60, dtype=np.uint8)
    raw = torch.from_numpy(arr).to(dev, non_blocking=True)
    return _unpack_raw60_tensor_gpu(raw, dtype=dtype)


def _blend_wdl_and_hl_gpu(wdl_logits: torch.Tensor, hl_win_prob: torch.Tensor) -> torch.Tensor:
    """Pure GPU WDL + 64-bin HL-Gauss blend -> contiguous ``(B, 3)`` float32."""
    wdl_p = torch.softmax(wdl_logits.float(), dim=-1)
    hl_wp = hl_win_prob.reshape(-1).float()
    wp_wdl = wdl_p[:, 0] + 0.5 * wdl_p[:, 1]
    wp = (0.5 * wp_wdl + 0.5 * hl_wp).clamp(0.0, 1.0)
    d = torch.minimum(wdl_p[:, 1], 2.0 * torch.minimum(wp, 1.0 - wp))
    w = (wp - 0.5 * d).clamp(0.0, 1.0)
    l = ((1.0 - wp) - 0.5 * d).clamp(0.0, 1.0)
    out = torch.stack([w, d, l], dim=-1)
    return out / out.sum(dim=-1, keepdim=True).clamp(min=1e-9)


def _blend_wdl_and_hl(wdl_probs: np.ndarray, hl_win_prob: np.ndarray) -> np.ndarray:
    wp_wdl = wdl_probs[:, 0] + 0.5 * wdl_probs[:, 1]
    wp = np.clip(0.5 * wp_wdl + 0.5 * hl_win_prob, 0.0, 1.0)
    d = np.minimum(wdl_probs[:, 1], 2.0 * np.minimum(wp, 1.0 - wp))
    w = np.clip(wp - 0.5 * d, 0.0, 1.0)
    l = np.clip((1.0 - wp) - 0.5 * d, 0.0, 1.0)
    out = np.stack([w, d, l], axis=-1)
    out /= np.clip(out.sum(axis=-1, keepdims=True), 1e-9, None)
    return np.ascontiguousarray(out, dtype=np.float32)


def _cp_from_q(q: float) -> int:
    wp = max(0.0005, min(0.9995, 0.5 * (q + 1.0)))
    return int(round(max(-1500.0, min(1500.0, 400.0 * math.log10(wp / (1.0 - wp))))))


def _wdl_to_permille(wdl: tuple[float, float, float]) -> tuple[int, int, int]:
    w, d, l = wdl
    s = max(1e-9, w + d + l)
    wp = int(round(w / s * 1000))
    dp = int(round(d / s * 1000))
    lp = max(0, 1000 - wp - dp)
    return wp, dp, lp


def _history_fens(board: chess.Board, max_plies: int = 120) -> list[str]:
    fens: list[str] = [board.fen()]
    tmp = board.copy(stack=True)
    popped = 0
    while tmp.move_stack and popped < max_plies:
        tmp.pop()
        popped += 1
        fens.append(tmp.fen())
    return fens


class Arl2GPUEvaluator:
    """Dual-speed GPU evaluator for Arl-2 (deep root K=4..6, fast leaf K=2)."""

    def __init__(
        self,
        checkpoint_or_model: str | Path | torch.nn.Module,
        *,
        device: str | None = None,
        use_bf16: bool = True,
        use_compile: bool = False,
        use_cuda_graph: bool = True,
        graph_batch_size: int = 32,
        root_loops: int = 4,
        root_adaptive: bool = False,
        leaf_loops: int = 2,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_bf16 = bool(
            use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.root_loops = int(root_loops)
        self.root_adaptive = bool(root_adaptive)
        self.leaf_loops = int(leaf_loops)
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda" and hasattr(torch.cuda, "CUDAGraph"))
        self.graph_batch_size = int(graph_batch_size)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_failed = False
        self._graph_loops: int = -1
        self._g_raw: torch.Tensor | None = None
        self._g_logits: torch.Tensor | None = None
        self._g_wdl: torch.Tensor | None = None
        self._g_unc: torch.Tensor | None = None
        self._g_mlh: torch.Tensor | None = None
        self._host_raw_buf: torch.Tensor | None = None

        if isinstance(checkpoint_or_model, torch.nn.Module):
            self.model = checkpoint_or_model.to(self.device)
            self.model.eval()
        else:
            import json as _json
            ckpt_path = Path(checkpoint_or_model)
            if ckpt_path.suffix.lower() == ".safetensors":
                from safetensors.torch import load_file as _st_load_file
                cfg_file = ckpt_path.parent / "config.json"
                if cfg_file.exists():
                    meta = _json.loads(cfg_file.read_text(encoding="utf-8"))
                    m_cfg = meta.get("model_config") or meta
                    cfg = LoopedChessformerConfig(**m_cfg)
                else:
                    cfg = LoopedChessformerConfig.from_preset("arl2_pro")
                model = build_model(cfg).to(self.device)
                sd = _st_load_file(str(ckpt_path), device="cpu")
                clean_sd = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
                model.load_state_dict(clean_sd, strict=True)
                model.eval()
                self.model = model
            else:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                cfg = LoopedChessformerConfig(**ckpt["model_config"])
                model = build_model(cfg).to(self.device)
                sd = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
                clean_sd = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
                model.load_state_dict(clean_sd, strict=True)
                model.eval()
                self.model = model

        self._compiled_fn = None
        if use_compile and self.device.type == "cuda" and hasattr(torch, "compile"):
            self._compiled_fn = torch.compile(self.model, mode="reduce-overhead")

        self.gpu_batches = 0
        self.gpu_evals = 0

    @torch.inference_mode()
    def _capture_leaf_cuda_graph(self) -> bool:
        if not self.use_cuda_graph or self._graph_failed:
            return False
        if self._graph is not None and self._graph_loops == self.leaf_loops:
            return True
        try:
            _ensure_device_consts(self.device)
            bsz = self.graph_batch_size
            self._g_raw = torch.zeros((bsz, 60), dtype=torch.uint8, device=self.device)
            self._host_raw_buf = torch.zeros((bsz, 60), dtype=torch.uint8, pin_memory=True)

            def _step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                x = _unpack_raw60_tensor_gpu(self._g_raw, dtype=torch.float32)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    out = self.model(x, num_loops=self.leaf_loops, compute_aux=False, compute_mlh=True)
                logits = out["policy_logits"].float()
                wdl = _blend_wdl_and_hl_gpu(out["wdl_logits"], out["win_prob"])
                unc = out["uncertainty_pred"].reshape(-1).float()
                mlh = out["mlh_pred"].reshape(-1).float()
                return logits, wdl, unc, mlh

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _step()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._g_logits, self._g_wdl, self._g_unc, self._g_mlh = _step()
            torch.cuda.synchronize()

            self._graph = g
            self._graph_loops = self.leaf_loops
            return True
        except Exception as exc:
            print(f"[Arl2GPUEvaluator] CUDA Graph capture failed, falling back to eager: {exc}", flush=True)
            self._graph_failed = True
            self._graph = None
            return False

    @torch.inference_mode()
    def _eval_raw60(
        self,
        raw60: np.ndarray,
        *,
        loops: int,
        adaptive: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = unpack_raw60_to_tensor_24ch_gpu(raw60, self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            if adaptive and hasattr(self.model, "forward_adaptive"):
                out = self.model.forward_adaptive(
                    x, k_min=min(4, loops), k_max=loops, uncertainty_threshold=0.04, compute_aux=False
                )
                mlh_t = torch.zeros((x.shape[0],), dtype=torch.float32, device=self.device)
            elif self._compiled_fn is not None and loops == self.leaf_loops:
                out = self._compiled_fn(x, num_loops=loops, compute_aux=False, compute_mlh=True)
                mlh_t = out["mlh_pred"].reshape(-1).float()
            else:
                out = self.model(x, num_loops=loops, compute_aux=False, compute_mlh=True)
                mlh_t = out["mlh_pred"].reshape(-1).float()

        policy_logits = np.ascontiguousarray(out["policy_logits"].float().cpu().numpy(), dtype=np.float32)
        wdl_probs = np.ascontiguousarray(
            _blend_wdl_and_hl_gpu(out["wdl_logits"], out["win_prob"]).cpu().numpy(), dtype=np.float32
        )
        unc = np.ascontiguousarray(out["uncertainty_pred"].reshape(-1).float().cpu().numpy(), dtype=np.float32)
        mlh = np.ascontiguousarray(mlh_t.cpu().numpy(), dtype=np.float32)
        self.gpu_batches += 1
        self.gpu_evals += int(raw60.shape[0])
        return policy_logits, wdl_probs, unc, mlh

    def eval_root_raw60(
        self, raw60: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._eval_raw60(raw60, loops=self.root_loops, adaptive=self.root_adaptive)

    @torch.inference_mode()
    def eval_leaf_raw60(
        self, raw60: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bsz = int(raw60.shape[0])
        if bsz <= self.graph_batch_size and self._capture_leaf_cuda_graph():
            arr = np.ascontiguousarray(raw60, dtype=np.uint8)
            self._host_raw_buf[:bsz].copy_(torch.from_numpy(arr))
            self._g_raw[:bsz].copy_(self._host_raw_buf[:bsz], non_blocking=True)
            self._graph.replay()
            policy_logits = np.ascontiguousarray(self._g_logits[:bsz].cpu().numpy(), dtype=np.float32)
            wdl_probs = np.ascontiguousarray(self._g_wdl[:bsz].cpu().numpy(), dtype=np.float32)
            unc = np.ascontiguousarray(self._g_unc[:bsz].cpu().numpy(), dtype=np.float32)
            mlh = np.ascontiguousarray(self._g_mlh[:bsz].cpu().numpy(), dtype=np.float32)
            self.gpu_batches += 1
            self.gpu_evals += bsz
            return policy_logits, wdl_probs, unc, mlh
        return self._eval_raw60(raw60, loops=self.leaf_loops, adaptive=False)

    @torch.inference_mode()
    def predict_reply(self, board: chess.Board, best_move: chess.Move) -> chess.Move | None:
        """Predict opponent's likeliest reply using Arl-2's auxiliary reply head (for Pondering)."""
        b_next = board.copy(stack=False)
        b_next.push(best_move)
        if b_next.is_game_over():
            return None
        from ..encoding.board import board_to_tensor_24ch

        x = torch.from_numpy(board_to_tensor_24ch(board)).unsqueeze(0).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            out = self.model(x, num_loops=self.leaf_loops, compute_aux=True)
        if "reply_logits" not in out:
            return None
        rep_logits = out["reply_logits"][0].float().cpu().numpy()
        mask = legal_move_mask(b_next)
        rep_logits[~mask] = -1e9
        best_idx = int(np.argmax(rep_logits))
        mv = decode_move(best_idx, b_next.turn, b_next)
        return mv if mv in b_next.legal_moves else None


@dataclass
class MCTS2Config:
    simulations: int = 800
    batch_size: int = 32
    cpuct: float = 1.75
    cpuct_base: float = 19652.0
    cpuct_factor: float = 2.0
    fpu_reduction: float = 0.33
    root_fpu_reduction: float = 0.20
    policy_temp: float = 1.35
    uncertainty_beta: float = 2.0
    mlh_weight: float = 0.015
    contempt: float = 0.0
    virtual_loss: float = 1.0
    temperature: float = 0.0
    reuse_tree: bool = True
    smart_pruning: bool = True
    time_budget_ms: float = 0.0
    max_time_ms: float = 0.0
    mate_solver_nodes: int = 4000
    cache_capacity: int = 200_000
    syzygy_path: str | None = None


@dataclass
class SearchResultV2:
    best_move: chess.Move | None
    best_move_san: str | None
    root_q_stm: float
    wdl_white: dict[str, int]
    cp_white: int
    root_uncertainty: float
    pv_uci: list[str]
    pv_san: list[str]
    top_moves: list[dict[str, Any]]
    simulations: int
    new_simulations: int
    reused_visits: int
    elapsed_ms: float
    nps: float
    cache_hits: int
    gpu_batches: int
    mate_found: int | None
    smart_pruned: bool
    panic_extended: bool
    syzygy_hit: bool = False


class Arl2HybridMCTS:
    """Native Rust Hybrid MCTS v2 wrapper with Syzygy hook & Pondering helper."""

    def __init__(self, evaluator: Arl2GPUEvaluator, cfg: MCTS2Config | None = None) -> None:
        if not RUST_MCTS_V2_AVAILABLE or Arl2MCTSEngine is None:
            raise ImportError(
                "Rust extension 'arl2_mcts_rs' is not installed. Build it with "
                "`cd rust_mcts_v2 && maturin develop --release`."
            )
        self.evaluator = evaluator
        self.cfg = cfg or MCTS2Config()
        self._engine = Arl2MCTSEngine(cache_capacity=int(self.cfg.cache_capacity))
        self._tb = None
        tb_dir = self.cfg.syzygy_path
        if tb_dir is None:
            default_tb = Path(__file__).resolve().parents[3] / "tools" / "syzygy"
            if default_tb.exists() and any(default_tb.glob("*.rtbw")):
                tb_dir = str(default_tb)
        if tb_dir and SYZYGY_AVAILABLE and Path(tb_dir).exists():
            self._tb = chess.syzygy.open_tablebase(tb_dir)
        self._ponder_thread: threading.Thread | None = None
        self._ponder_lock = threading.Lock()

    def close(self) -> None:
        if self._tb is not None:
            try:
                self._tb.close()
            except Exception:
                pass
            self._tb = None

    def clear_cache(self) -> None:
        self._engine.clear_cache()

    def clear_tree(self) -> None:
        self._engine.clear_tree()

    def _probe_syzygy(self, board: chess.Board) -> tuple[chess.Move, int] | None:
        if self._tb is None or len(board.piece_map()) > 5:
            return None
        try:
            best_mv: chess.Move | None = None
            best_wdl = -2
            best_score = -10_000_000
            for mv in board.legal_moves:
                is_zeroing = board.is_zeroing(mv)
                is_queen_promo = mv.promotion == chess.QUEEN
                board.push(mv)
                if board.is_checkmate():
                    board.pop()
                    return mv, 2
                if (
                    board.is_stalemate()
                    or board.is_insufficient_material()
                    or board.is_repetition(2)
                    or board.is_fifty_moves()
                ):
                    wdl = 0
                    dtz = 0
                else:
                    wdl = -self._tb.probe_wdl(board)
                    try:
                        dtz = -self._tb.probe_dtz(board)
                    except Exception:
                        dtz = 0
                    if wdl == 2 and not is_zeroing and (board.halfmove_clock + abs(dtz) > 100):
                        wdl = 1
                board.pop()

                if wdl == 2:
                    sc = 2_000_000 - abs(dtz)
                    if is_zeroing:
                        sc += 500_000 + (100_000 if is_queen_promo else 0)
                elif wdl == 1:
                    sc = 1_000_000 + (100_000 if is_zeroing else 0) - abs(dtz)
                elif wdl == 0:
                    sc = 0
                elif wdl == -1:
                    sc = -1_000_000 + abs(dtz)
                else:
                    sc = -2_000_000 - (500_000 if is_zeroing else 0) + abs(dtz)

                if sc > best_score:
                    best_score = sc
                    best_mv = mv
                    best_wdl = wdl
            if best_mv is None:
                return None
            return best_mv, best_wdl
        except Exception:
            return None

    def search(
        self,
        board: chess.Board,
        *,
        simulations: int | None = None,
        temperature: float | None = None,
        time_budget_ms: float | None = None,
        max_time_ms: float | None = None,
        top_k: int = 5,
    ) -> SearchResultV2:
        c = self.cfg
        # Optional exact Syzygy 5-piece endgame tablebase probe
        tb_hit = self._probe_syzygy(board)
        if tb_hit is not None:
            tb_mv, tb_wdl = tb_hit
            if tb_wdl >= 2:
                q_stm = 1.0
                wdl_stm = (1.0, 0.0, 0.0)
            elif tb_wdl == 1:
                q_stm = 0.25
                wdl_stm = (0.3, 0.7, 0.0)
            elif tb_wdl == 0:
                q_stm = 0.0
                wdl_stm = (0.0, 1.0, 0.0)
            elif tb_wdl == -1:
                q_stm = -0.25
                wdl_stm = (0.0, 0.7, 0.3)
            else:
                q_stm = -1.0
                wdl_stm = (0.0, 0.0, 1.0)
            wdl_w = wdl_stm if board.turn == chess.WHITE else (wdl_stm[2], wdl_stm[1], wdl_stm[0])
            wp, dp, lp = _wdl_to_permille(wdl_w)
            q_white = q_stm if board.turn == chess.WHITE else -q_stm
            cp_white = _cp_from_q(q_white)
            wdl_dict = {"win": wp, "draw": dp, "loss": lp}
            return SearchResultV2(
                best_move=tb_mv,
                best_move_san=board.san(tb_mv),
                root_q_stm=q_stm,
                wdl_white=wdl_dict,
                cp_white=cp_white,
                root_uncertainty=0.0,
                pv_uci=[tb_mv.uci()],
                pv_san=[board.san(tb_mv)],
                top_moves=[
                    {
                        "uci": tb_mv.uci(),
                        "san": board.san(tb_mv),
                        "visits": 1,
                        "visit_share": 1.0,
                        "prior": 1.0,
                        "q_white": q_white,
                        "wdl_white": wdl_dict,
                        "cp_white": cp_white,
                    }
                ],
                simulations=1,
                new_simulations=0,
                reused_visits=0,
                elapsed_ms=0.1,
                nps=0.0,
                cache_hits=0,
                gpu_batches=0,
                mate_found=None,
                smart_pruned=True,
                panic_extended=False,
                syzygy_hit=True,
            )

        with self._ponder_lock:
            raw = self._engine.search(
                board.fen(),
                _history_fens(board),
                self.evaluator.eval_root_raw60,
                self.evaluator.eval_leaf_raw60,
                simulations=int(c.simulations if simulations is None else simulations),
                batch_size=max(1, int(c.batch_size)),
                cpuct=float(c.cpuct),
                cpuct_base=float(c.cpuct_base),
                cpuct_factor=float(c.cpuct_factor),
                fpu_reduction=float(c.fpu_reduction),
                root_fpu_reduction=float(c.root_fpu_reduction),
                policy_temp=float(c.policy_temp),
                uncertainty_beta=float(c.uncertainty_beta),
                mlh_weight=float(c.mlh_weight),
                contempt=float(c.contempt),
                virtual_loss=float(c.virtual_loss),
                temperature=float(c.temperature if temperature is None else temperature),
                top_k=int(top_k),
                reuse_tree=bool(c.reuse_tree),
                smart_pruning=bool(c.smart_pruning),
                time_budget_ms=float(c.time_budget_ms if time_budget_ms is None else time_budget_ms),
                max_time_ms=float(c.max_time_ms if max_time_ms is None else max_time_ms),
                mate_solver_nodes=int(c.mate_solver_nodes),
            )

        best_uci: str | None = raw["best_move_uci"]
        best_move = chess.Move.from_uci(best_uci) if best_uci else None
        best_san = board.san(best_move) if best_move else None

        wdl_stm = tuple(float(x) for x in raw["root_wdl_stm"])
        q_stm = float(raw["root_q_stm"])
        if raw["mate_found"] is not None:
            wdl_w = (1.0, 0.0, 0.0) if board.turn == chess.WHITE else (0.0, 0.0, 1.0)
        else:
            wdl_w = wdl_stm if board.turn == chess.WHITE else (wdl_stm[2], wdl_stm[1], wdl_stm[0])
        wp, dp, lp = _wdl_to_permille(wdl_w)
        q_white = q_stm if board.turn == chess.WHITE else -q_stm

        pv_uci = list(raw["pv_uci"])
        pv_san: list[str] = []
        tmp = board.copy(stack=False)
        for u in pv_uci:
            mv = chess.Move.from_uci(u)
            if mv not in tmp.legal_moves:
                break
            pv_san.append(tmp.san(mv))
            tmp.push(mv)

        top_moves: list[dict[str, Any]] = []
        for item in raw["top_moves"]:
            mv = chess.Move.from_uci(item["uci"])
            qs = float(item["q_stm"])
            ws = tuple(float(x) for x in item["wdl_stm"])
            ww = ws if board.turn == chess.WHITE else (ws[2], ws[1], ws[0])
            cwp, cdp, clp = _wdl_to_permille(ww)
            qw = qs if board.turn == chess.WHITE else -qs
            top_moves.append(
                {
                    "uci": item["uci"],
                    "san": board.san(mv),
                    "visits": int(item["visits"]),
                    "visit_share": round(float(item["visit_share"]), 4),
                    "prior": round(float(item["prior"]), 4),
                    "q_white": round(qw, 4),
                    "wdl_white": {"win": cwp, "draw": cdp, "loss": clp},
                    "cp_white": _cp_from_q(qw),
                    "terminal_win": bool(item.get("terminal_win", False)),
                    "mate_ply": item.get("mate_ply"),
                }
            )

        return SearchResultV2(
            best_move=best_move,
            best_move_san=best_san,
            root_q_stm=round(q_stm, 4),
            wdl_white={"win": wp, "draw": dp, "loss": lp},
            cp_white=_cp_from_q(q_white),
            root_uncertainty=round(float(raw["root_uncertainty"]), 4),
            pv_uci=pv_uci,
            pv_san=pv_san,
            top_moves=top_moves,
            simulations=int(raw["simulations"]),
            new_simulations=int(raw["new_simulations"]),
            reused_visits=int(raw["reused_visits"]),
            elapsed_ms=round(float(raw["elapsed_ms"]), 1),
            nps=round(float(raw["nps"]), 1),
            cache_hits=int(raw["cache_hits"]),
            gpu_batches=int(raw["gpu_batches"]),
            mate_found=raw["mate_found"],
            smart_pruned=bool(raw["smart_pruned"]),
            panic_extended=bool(raw["panic_extended"]),
        )

    def ponder_background(self, board: chess.Board, my_move: chess.Move, simulations: int = 256) -> chess.Move | None:
        """Predict opponent reply with Arl-2's reply head and pre-warm the reused tree."""
        reply_mv = self.evaluator.predict_reply(board, my_move)
        if reply_mv is None:
            return None
        b_ponder = board.copy(stack=True)
        b_ponder.push(my_move)
        b_ponder.push(reply_mv)

        def _worker() -> None:
            try:
                self.search(b_ponder, simulations=simulations, time_budget_ms=0.0)
            except Exception:
                pass

        self._ponder_thread = threading.Thread(target=_worker, daemon=True)
        self._ponder_thread.start()
        return reply_mv

    def wait_ponder(self, timeout: float = 0.5) -> None:
        if self._ponder_thread is not None and self._ponder_thread.is_alive():
            self._ponder_thread.join(timeout=timeout)
