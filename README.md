<p align="center">
  <img src="assets/arl2_banner.png" alt="Arl-2 Pro Looped Chessformer Banner" width="100%" />
</p>

<div align="center">

# Arl-2 Pro: Adaptive Latent-Depth Looped Chessformer

**From-scratch `41.62M` neural chess engine with native Rust Hybrid MCTS v2.2 (`CUDA Graph`, `Syzygy 3-4-5`, `Mate-Solver`), achieving `2,435 Elo` at `0-Search`, `~3,068 Elo` vs Stockfish 19 (`UCI_LimitStrength`), and an official non-provisional `2,639` Lichess Blitz BOT rating.**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-PaytrizzResearch%2FArl--2-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/PaytrizzResearch/Arl-2)
[![Lichess BOT](https://img.shields.io/badge/Lichess%20BOT-Arl2Pro%20(2639%20Blitz)-22C55E?style=flat-square&logo=lichess&logoColor=white)](https://lichess.org/@/Arl2Pro)
[![Stockfish 19](https://img.shields.io/badge/vs%20Stockfish%2019-~3%2C068%20Elo-D4AF37?style=flat-square)](#verified-benchmarks)
[![0-Search Elo](https://img.shields.io/badge/0--Search%20Elo-2%2C435-38BDF8?style=flat-square)](#verified-benchmarks)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-BF16%20%2B%20CUDA%20Graph-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Rust MCTS](https://img.shields.io/badge/Rust%20MCTS-arl2__mcts__rs-000000?style=flat-square&logo=rust)](rust_mcts_v2/)
[![Website](https://img.shields.io/badge/PayTrizz%20Research-paytrizz.com-D4AF37?style=flat-square)](https://paytrizz.com)

</div>

**Arl-2 Pro** is a 100% *from-scratch* neural chess engine developed by **[PayTrizz Research](https://paytrizz.com)** (founded by Syahril Haryono), superseding [`Arl-1`](https://github.com/Paytrizz-Research/Arl-1) with a **Looped Chessformer** trunk, **24-channel tactical input**, **HL-Gauss distributional value**, **uncertainty-weighted Hybrid Rust MCTS v2.2**, and a **localhost Lichess BOT Control Panel**.

- **Open Weights (FP32 SafeTensors):** [`PaytrizzResearch/Arl-2`](https://huggingface.co/PaytrizzResearch/Arl-2) (`arl-2-pro.safetensors`, `41,615,189` params)
- **Official Lichess BOT:** [`BOT Arl2Pro`](https://lichess.org/@/Arl2Pro) (non-provisional Blitz **`2,639`**, `14` rated games, `rd=106`, **`+261 Elo`** above `Arl-1 Pro` at `2,378`)
- **Verified Local Benchmarks (RTX 4060 Laptop GPU):**
  - **`0-Search` (`K=4`, `54.7 ms/move`, zero tree search):** **`2,434.9 Elo`** vs Stockfish 19 (`2400`) and **`65.0%`** (`5W-3D-2L`, `+107.5 Elo`) vs `Maia3-79M (2600)`
  - **`1-Ply` (zero MCTS):** **`2,747.2 Elo`** vs Stockfish 19 (`2600`, `70.0%`)
  - **Hybrid Rust MCTS v2.2 (`CUDA Graph B=32`, `~0.46s/move`, `Syzygy 3-4-5`):** **`3,070.4 Elo`** vs Stockfish 19 (`3000`) and **`3,065.1 Elo`** vs Stockfish 19 (`3100`) -> **`~3,068 Elo`** combined average
- **License:** **Apache-2.0** with mandatory attribution to PayTrizz Research (see [`NOTICE`](NOTICE)).

---

## Key Innovations in `Arl-2`

1. **Adaptive Latent-Depth *Looped Chessformer* (Zero ResNet/CNN):**
   - Prelude (`4L`) + weight-tied SmolGen Tactical Core (`4L`) looped `K` times (`K=1..6`, learned step embeddings + anchored residual) + Coda (`4L`), `d_model=512`, `n_heads=16`, `d_ff=1024` (SwiGLU), RMSNorm, QK-Norm, and 2D Relative Position Bias.
   - Exact parameter count: **`41,615,189` (`41.62M`)**.
2. **24-Channel Tactical Input Representation:**
   - Canonical 20 planes (mirrored vertically when Black to move) plus 4 explicit tactical bitboard planes: `in_check`, `own_attacks`, `opp_attacks`, and `pinned_pieces`.
3. **6 Multi-Task Output Heads:**
   - Source-Destination Attention Policy (`1,858` canonical moves including 66 underpromotions), Auxiliary Opponent-Reply Head (`1,858`, skipped at inference for zero overhead), Square-Preserving WDL (`3`), **HL-Gauss 64-Bin Distributional Value**, **Value-Error / Uncertainty Head**, and **Moves-Left Head (MLH)**.
4. **Native Rust Hybrid MCTS v2.2 (`rust_mcts_v2/` / `arl2_mcts_rs`):**
   - Bit-exact native 24-ch Rust `raw60` bitboard encoder (`max_abs_diff = 0.0`).
   - Flat arena allocator, persistent tree reuse across plies, Zobrist transposition cache, collision-free batched leaf gathering (`B=32`).
   - **Hybrid CPU Mini Alpha-Beta Exact Mate-Solver** (Mate-in-1 and Mate-in-2, `0.00 ms`, `0` GPU calls) + 1-ply root mate-blunder shield + proven terminal bound propagation.
   - Lc0 policy temperature (`1.35`), dynamic FPU (`sqrt(visited_policy)`), KataGo uncertainty-weighted backup & variance-scaled `c_puct`, dual-speed looped inference (`K_root=4 / K_leaf=2`), MLH endgame conversion bonus (`0.015`), dynamic contempt, and smart pruning with panic time extension.
   - **Static `torch.cuda.CUDAGraph` (`B=32`)** delivering **`~1,570 NPS`** on an RTX 4060 Laptop GPU (`2.87x` faster than eager BF16).
   - **Syzygy 3-4-5 Endgame Tablebase** integration with DTZ zeroing-move prioritization and anti-repetition/50-move guards.
5. **Web Control Panel (`bot_panel/`):**
   - Localhost dark-mode web UI for managing `lichess_bot_v2.py` with 1-click presets (`Blitz 3+2`, `Bullet 1+0/1+1`, `Rapid 10+0`, `Monster 2800-3200`, `Standby`), account/token verification, 1-click BOT upgrade, manual challenges, and colored live logs.

---

## Training Summary (`Arl-2 Pro v2.1`)

Trained from scratch with **Muon + AdamW** hybrid optimizer and a **WSD (Warmup-Stable-Decay)** schedule in BF16 on **`200.2M` curated chess positions**:

- **Data sources (all open datasets):** Lichess Stockfish Eval DB (`depth >= 22`, annealed to `depth >= 30`), Lichess Tactical Puzzles (`Popularity >= 70`, `NbPlays >= 50`, `Rating >= 1100`, annealed to `>= 1800`), Lichess High-Elo Games (`>= 2200`, annealed to `>= 2400`), and Stockfish Fishtest data.
- **Format:** Custom compact **80-byte binary record** (`SAMPLE_V2_DTYPE`) with Multi-PV top-3 moves, opponent reply (`t+1`), tactical bitboards, centipawn score, depth, and source flags.
- **Stage A Pretrain (`73,983` steps):** `val_loss=4.2725`, `val_top1_acc=57.90%`.
- **Stage B Annealing (`35,203` steps, `depth >= 30`, full cosine decay):**
  - `val_loss`: **`4.1588`**
  - `val_policy_loss`: **`1.2751`**
  - `val_reply_loss`: **`1.6976`**
  - `val_wdl_loss`: **`0.7251`**
  - `val_hl_loss`: **`2.5516`**
  - `val_unc_loss`: **`0.0086`**
  - `val_top1_acc`: **`59.92%`**

---

## Verified Benchmarks

<p align="center">
  <img src="assets/arl2_benchmarks.png" alt="Arl-2 Pro Verified Benchmarks" width="100%" />
</p>

Every local `.json` and `.pgn` match file is published in [`benchmarks/`](benchmarks/). All Stockfish and Maia3 matches use paired openings (playing both White and Black).

### 1. Official Lichess Live Rating (`BOT Arl2Pro`)

Transparent side-by-side comparison on the public Lichess Blitz BOT pool (`180+2 rated`):

| Engine | Lichess Account | Official Blitz Rating | Games / RD | Notes |
|---|---|---:|---:|---|
| `Arl-1 Pro` (`25.8M`) | [`BOT Paytrizz`](https://lichess.org/@/Paytrizz) | `2,378` (peak `2,466`) | `33+` games | No book, no tablebase |
| **`Arl-2 Pro v2.1` (`41.6M`)** | **[`BOT Arl2Pro`](https://lichess.org/@/Arl2Pro)** | **`2,639`** (`+261 Elo`) | `14` games (`rd=106`, non-provisional) | Held `2934`, `2901`, `2895`, `2810` to draws; `0` drops `>= 120cp` in Stockfish 19 audit |

> **Honest scaling note:** The Lichess Blitz BOT pool is roughly 350 to 450 Elo stricter than Stockfish's `UCI_LimitStrength` scale. Reaching `3,000` on the Lichess Blitz BOT ladder typically corresponds to `~3,400+` CCRL strength. While `Arl-2 Pro v2.1` reached **`~3,068 Elo` vs Stockfish 19 (`UCI_LimitStrength`)**, its honest official Lichess Blitz BOT rating settled at **`2,639`** against a tough `~2,780` average opponent field (dominated by C++ NNUE engines).

### 2. Held-Out 500 Tactical Puzzles (`0-Search`, Zero MCTS)

Source: [`benchmarks/bench_v21_puzzles_500.json`](benchmarks/bench_v21_puzzles_500.json)

| Mode | Solved (%) | 1st-Move Acc (%) | Avg Loops | ms / Puzzle |
|---|---:|---:|---:|---:|
| Fixed `K=1` | `79.8%` | `87.6%` | `2.34` | `98.19 ms` |
| Fixed `K=2` | `82.4%` | `89.4%` | `4.74` | `147.44 ms` |
| **Fixed `K=4` (optimal)** | **`85.0%`** | **`90.6%`** | `9.65` | `243.91 ms` |
| Fixed `K=6` | `83.8%` | `89.8%` | `14.36` | `286.06 ms` |
| Adaptive (`K=2->6`) | `82.6%` | `90.0%` | `10.70` | `334.12 ms` |

### 3. Paired-Opening Matches (RTX 4060 Laptop GPU)

| Mode / Search | Opponent | W / D / L | Score | Est. Elo | Avg ms/move | Avg Sims (Reused) | Artifact |
|---|---|---:|---:|---:|---:|---:|---|
| **`0-Ply` (`K=4` fixed, no search)** | Stockfish 19 (`2400`) | `4 / 3 / 3` | **`55.0%`** | **`2,434.9`** | `54.7 ms` | `1` | [`json`](benchmarks/eval_v21_0ply_k4_sf2400.json) |
| `0-Ply` (Adaptive `2->6`, no search) | Stockfish 19 (`2400`) | `2 / 4 / 4` | `40.0%` | `2,329.6` | `80.3 ms` | `1` | [`json`](benchmarks/eval_v21_0ply_sf2400.json) |
| `0-Ply` (Adaptive `2->6`, no search) | `Maia3-79M (2600)` | `5 / 3 / 2` | **`65.0%`** | **`2,707.5`** (`+107.5`) | `74.0 ms` | `1` | [`json`](benchmarks/eval_v21_0ply_maia2600.json) |
| **`1-Ply` (Adaptive `2->6`, no MCTS)** | Stockfish 19 (`2600`) | `5 / 4 / 1` | **`70.0%`** | **`2,747.2`** | `223.0 ms` | - | [`json`](benchmarks/eval_v21_1ply_sf2600.json) |
| Hybrid MCTS v2 (eager BF16) | Stockfish 19 (`2800`) | `7 / 2 / 1` | **`80.0%`** | **`3,040.8`** | `520.6 ms` | `344.5` (`55.7`) | [`json`](benchmarks/eval_v21_mctsv2_sf2800.json) |
| Hybrid MCTS v2 (eager BF16) | Stockfish 19 (`3000`) | `2 / 6 / 2` | `50.0%` | `3,000.0` | `552.9 ms` | `394.3` (`71.2`) | [`json`](benchmarks/eval_v21_mctsv2_sf3000.json) |
| **Hybrid MCTS v2.2 (`CUDA Graph B=32`)** | Stockfish 19 (`3000`) | `3 / 6 / 1` | **`60.0%`** | **`3,070.4`** | `475.1 ms` | `1,112.3` (`229.4`) | [`json`](benchmarks/eval_v22_mctsv2_sf3000.json) |
| **Hybrid MCTS v2.2 (`CUDA Graph B=32`)** | Stockfish 19 (`3100`) | `1 / 7 / 2` | **`45.0%`** | **`3,065.1`** | `443.6 ms` | `1,146.3` (`271.7`) | [`json`](benchmarks/eval_v22_mctsv2_sf3100.json) |

Combined 20-game Stockfish 19 `3000 / 3100` average for **Hybrid MCTS v2.2**: **`4W-13D-3L` (`~3,067.8 Elo`)**.

### Highlight Game: Checkmating Stockfish 19 (Elo 3100)

Game #7 from [`benchmarks/eval_v22_mctsv2_sf3100.pgn`](benchmarks/eval_v22_mctsv2_sf3100.pgn) (Caro-Kann, **Arl-2 Pro v2.1 1-0 Stockfish 19 Elo 3100**, finishing with **`101. Ra6#`**):

<p align="center">
  <img src="assets/arl2_pro_vs_sf3100_win.gif" alt="Arl-2 Pro defeating Stockfish 19 Elo 3100 with 101. Ra6#" width="480" />
</p>

<details>
<summary>View Full PGN (Caro-Kann, 101. Ra6#)</summary>

```pgn
[Event "Arl-2 v2.1 Hybrid MCTS v2 vs SF19 3100"]
[Site "?"]
[Date "????.??.??"]
[Round "?"]
[White "Arl-2 Pro v2.1"]
[Black "Stockfish19_3100"]
[Result "1-0"]
[Opening "CaroKann"]

1. e4 c6 2. d4 d5 3. Nc3 dxe4 4. Nxe4 Bf5 5. Ng3 Bg6 6. Nf3 e6 7. h4 h6 8. Ne5 Bh7 9. Bd3 Bxd3 10. Qxd3 Nd7 11. Qe2 Ngf6 12. Bf4 Qa5+ 13. c3 Nd5 14. Bd2 Nxe5 15. dxe5 Qb5 16. b3 Qxe2+ 17. Kxe2 Be7 18. c4 Nb4 19. Bc3 c5 20. Ne4 h5 21. Bxb4 cxb4 22. Rhd1 Rc8 23. Rd4 f6 24. Rad1 Rc7 25. exf6 gxf6 26. f4 Rg8 27. Kf3 f5 28. Ng5 Rg6 29. g3 b6 30. Kg2 a5 31. R4d2 a4 32. Nf3 a3 33. Kh3 Ra7 34. Re2 Rb7 35. Rde1 b5 36. Ne5 Rh6 37. Rc2 bxc4 38. Nxc4 Rb5 39. Ne3 Bf6 40. Rc6 Bd4 41. Nc2 Bf2 42. Re2 Bg1 43. Kg2 Ba7 44. Rc4 Rc5 45. Rxb4 Rc3 46. Ne1 Rg6 47. Nf3 Kd8 48. Ng5 e5 49. fxe5 Ke8 50. Ra4 Bb6 51. e6 Be3 52. e7 Rd6 53. Rxa3 Kxe7 54. Nf3 Re6 55. Ra4 Kd7 56. Rb4 f4 57. gxf4 Rf6 58. Rc4 Rxc4 59. Ne5+ Kc7 60. Nxc4 Bxf4 61. Re7+ Kc6 62. a4 Kc5 63. a5 Kb5 64. Rd7 Rc6 65. Kf3 Bc7 66. Rd5+ Kb4 67. Rxh5 Kxb3 68. Nb6 Bd8 69. Rb5+ Kc3 70. h5 Rh6 71. Kg4 Rc6 72. Rf5 Kb4 73. Rd5 Bf6 74. h6 Ba1 75. h7 Rh6 76. Rh5 Rc6 77. Nd7 Rc7 78. Rd5 Ra7 79. Kf5 Ra6 80. Kg5 Re6 81. Nb8 Kc4 82. Rd1 Re7 83. Rxa1 Rxh7 84. a6 Ra7 85. Ra5 Ra8 86. Nc6 Rxa6 87. Ne5+ Kd4 88. Nf3+ Kd3 89. Ne5+ Ke4 90. Rxa6 Kxe5 91. Ra4 Ke6 92. Ra5 Ke7 93. Kf5 Kd6 94. Kf6 Kc6 95. Ke7 Kc7 96. Rc5+ Kb7 97. Kd7 Kb6 98. Rh5 Kb7 99. Rh6 Ka7 100. Kc8 Ka8 101. Ra6# 1-0
```

</details>

---

## Quickstart

### 1. Environment & Native Rust MCTS v2 Build

```bash
pip install torch python-chess numpy pyyaml tqdm zstandard httpx fastapi uvicorn safetensors huggingface_hub maturin
cd rust_mcts_v2
maturin develop --release
cd ..
```

### 2. Download Open Weights from Hugging Face

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download(repo_id="PaytrizzResearch/Arl-2", filename="arl-2-pro.safetensors")
config  = hf_hub_download(repo_id="PaytrizzResearch/Arl-2", filename="config.json")
```

### 3. Run Inference + Hybrid Rust MCTS v2.2

```python
import chess
from arl_chess2.search.mcts_v2 import Arl2GPUEvaluator, Arl2HybridMCTS, MCTS2Config

evaluator = Arl2GPUEvaluator(
    weights,  # supports both .safetensors (with adjacent config.json) and .pt
    use_bf16=True,
    use_cuda_graph=True,
    graph_batch_size=32,
    root_loops=4,
    leaf_loops=2,
)
engine = Arl2HybridMCTS(evaluator, MCTS2Config(simulations=1200, batch_size=32, mlh_weight=0.015))
result = engine.search(chess.Board(), time_budget_ms=500.0, max_time_ms=800.0)
print(result.best_move_san, result.cp_white, result.simulations, f"{result.nps:.0f} NPS")
```

### 4. Run on Lichess (CLI or Web Control Panel)

Save your Lichess OAuth token (`challenge:read`, `challenge:write`, `bot:play`) in `.lichess_token` (gitignored) or set `LICHESS_TOKEN`:

```powershell
# Upgrade a fresh 0-game account to BOT once
python scripts/lichess_bot_v2.py --upgrade-to-bot

# Launch the localhost Web Control Panel (http://127.0.0.1:8020)
powershell -ExecutionPolicy Bypass -File start_bot_panel.ps1
```

Optional assets (gitignored under `tools/`):
- **Syzygy 3-4-5 endgame tablebases:** `python scripts/download_syzygy.py`
- **Polyglot opening book:** place any `.bin` book at `tools/books/opening.bin` (or pass `--no-opening-book`).

### 5. Run Verification Tests

```bash
python tests/test_arl2_core.py
python tests/test_mcts_v2.py
python tests/test_syzygy_endgame.py
python tests/test_lichess_bot_v2.py
python tests/test_bot_panel.py
```

---

## Repository Structure

```text
Arl-2/
├── src/arl_chess2/      # Looped Chessformer, 24-ch encoding, Muon optimizer, MCTS v2 wrapper
├── rust_mcts_v2/        # Native Rust Hybrid MCTS v2 (PyO3 + shakmaty + Mate-Solver)
├── scripts/             # Dataset builder, trainer, eval suite, Syzygy downloader, Lichess bot
├── bot_panel/           # FastAPI localhost Web Control Panel for Lichess BOT
├── configs/             # arl2_mini / arl2_base / arl2_pro_v21 YAML configs
├── benchmarks/          # Verified JSON & PGN benchmark files (puzzles, 0-ply, 1-ply, MCTS v2.2)
├── tests/               # Core, pipeline, MCTS v2, Syzygy regression, Lichess bot & panel tests
├── LICENSE              # Apache-2.0
└── NOTICE               # Mandatory attribution to PayTrizz Research
```

---

## Citation & License

Licensed under **Apache-2.0** with mandatory attribution to **PayTrizz Research** (`https://paytrizz.com`). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

```bibtex
@misc{paytrizz2026arl2,
  title  = {Arl-2 Pro: Adaptive Latent-Depth Looped Chessformer with Native Rust Hybrid MCTS},
  author = {Syahril Haryono and PayTrizz Research},
  year   = {2026},
  url    = {https://github.com/Paytrizz-Research/Arl-2}
}
```
