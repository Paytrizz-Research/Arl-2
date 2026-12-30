"""Generate PayTrizz Research visual assets for the Arl-2 Pro release.

Produces:
- assets/arl2_banner.png                               (1280x420 hero banner)
- assets/arl2_benchmarks.png                           (1440x620 2-panel dark-theme chart)
- assets/arl2_pro_vs_sf3100_win.gif                    (Animated replay: Arl-2 Pro 1-0 SF 19 3100, 101. Ra6#)
- hf_release/paytrizz_covers/arl2_cover_banner_16x10.png      (1600x1000 editorial cover)
- hf_release/paytrizz_covers/arl2_cover_benchmarks_16x10.png  (1600x1000 editorial cover)
- hf_release/paytrizz_covers/arl2_cover_checkmate_16x10.png   (1600x1000 editorial cover)
"""

from __future__ import annotations

import json
from pathlib import Path

import chess
import chess.pgn
import chess.svg
import fitz  # PyMuPDF
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
BENCH = ROOT / "benchmarks"
COVERS = ROOT / "hf_release" / "paytrizz_covers"

BG = "#0B1120"
PANEL = "#111827"
CARD = "#162033"
BORDER = "#24324B"
GOLD = "#D4AF37"
GOLD_SOFT = "#F3D977"
CYAN = "#38BDF8"
GREEN = "#22C55E"
AMBER = "#F59E0B"
RED = "#EF4444"
VIOLET = "#A78BFA"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
SLATE_BAR = "#475569"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_board_motif(draw: ImageDraw.ImageDraw, W: int, H: int, start_x: int, sq: int = 52) -> None:
    rows = (H // sq) + 2
    cols = ((W - start_x) // sq) + 2
    for r in range(rows):
        for c in range(cols):
            x0 = start_x + c * sq
            y0 = r * sq
            if (r + c) % 2 == 0:
                alpha = max(6, min(34, int(6 + (c * 2.8))))
                draw.rectangle([x0, y0, x0 + sq, y0 + sq], fill=(212, 175, 55, alpha))
            else:
                alpha = max(10, min(42, int(10 + (c * 2.2))))
                draw.rectangle([x0, y0, x0 + sq, y0 + sq], fill=(56, 189, 248, alpha // 3))


def _render_svg_to_pil(svg_text: str, size_px: int) -> Image.Image:
    doc = fitz.open(stream=svg_text.encode("utf-8"), filetype="svg")
    page = doc[0]
    scale = size_px / page.rect.width
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img


def generate_banner() -> Path:
    W, H = 1280, 420
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img, "RGBA")

    _draw_board_motif(draw, W, H, start_x=810, sq=52)

    # Smooth left fade for legible typography
    for x in range(740, 1090):
        t = max(0.0, min(1.0, (1090 - x) / 350.0))
        draw.line([(x, 0), (x, H)], fill=(11, 17, 32, int(255 * t)))
    draw.rectangle([0, 0, 740, H], fill=(11, 17, 32, 255))

    # Top gold accent bar and bottom rule
    draw.rectangle([0, 0, W, 5], fill=GOLD)
    draw.rectangle([0, H - 2, W, H], fill=BORDER)

    # Eyebrow pill
    f_eyebrow = _load_font(15, bold=True)
    eyebrow = "PAYTRIZZ RESEARCH  |  OPEN WEIGHTS  |  APACHE-2.0"
    ew = draw.textlength(eyebrow, font=f_eyebrow)
    draw.rounded_rectangle([64, 42, 64 + ew + 34, 76], radius=17, fill=(212, 175, 55, 30), outline=GOLD, width=1)
    draw.text((81, 50), eyebrow, font=f_eyebrow, fill=GOLD_SOFT)

    # Title + gold accent subtitle
    f_title = _load_font(74, bold=True)
    f_title_sub = _load_font(34, bold=True)
    f_sub = _load_font(23, bold=False)
    f_meta = _load_font(17, bold=False)

    draw.text((64, 96), "Arl-2 Pro", font=f_title, fill=TEXT)
    tw = draw.textlength("Arl-2 Pro", font=f_title)
    draw.text((64 + tw + 22, 132), "Looped Chessformer", font=f_title_sub, fill=GOLD)

    draw.text(
        (64, 194),
        "41.62M Adaptive Latent-Depth Neural Chess Engine (Zero ResNet / CNN)",
        font=f_sub,
        fill="#E2E8F0",
    )
    draw.text(
        (64, 232),
        "24-Ch Tactical Input  |  200.2M Positions  |  Rust Hybrid MCTS v2.2 + CUDA Graph + Syzygy",
        font=f_meta,
        fill=MUTED,
    )

    # 4 stat cards
    cards = [
        ("~3,068 Elo", "vs Stockfish 19 (MCTS v2.2)", GOLD),
        ("2,639 Blitz", "Official Lichess BOT (+261)", GREEN),
        ("2,435 Elo", "0-Search K=4 (54.7ms/mv)", CYAN),
        ("85.0% / 65%", "500 Puzzles | vs Maia3-2600", VIOLET),
    ]
    cw, ch, gap = 272, 86, 20
    cx0, cy0 = 64, 286
    f_val = _load_font(27, bold=True)
    f_lbl = _load_font(15, bold=False)
    for i, (val, lbl, accent) in enumerate(cards):
        x0 = cx0 + i * (cw + gap)
        draw.rounded_rectangle([x0, cy0, x0 + cw, cy0 + ch], radius=12, fill=CARD, outline=BORDER, width=1)
        draw.rounded_rectangle([x0, cy0, x0 + 5, cy0 + ch], radius=3, fill=accent)
        draw.text((x0 + 20, cy0 + 15), val, font=f_val, fill=TEXT)
        draw.text((x0 + 20, cy0 + 54), lbl, font=f_lbl, fill=MUTED)

    # Bottom-right domain tag
    tag_txt = "paytrizz.com/models"
    f_tag = _load_font(14, bold=True)
    tag_w = draw.textlength(tag_txt, font=f_tag)
    draw.text((W - 64 - tag_w, H - 30), tag_txt, font=f_tag, fill=GOLD_SOFT)

    out = ASSETS / "arl2_banner.png"
    img.save(out, format="PNG", optimize=True)
    print(f"[Asset] Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def generate_benchmark_chart() -> Path:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "font.family": "DejaVu Sans",
        }
    )

    # Load live JSON values
    sf3100 = json.loads((BENCH / "eval_v22_mctsv2_sf3100.json").read_text(encoding="utf-8"))
    sf3000 = json.loads((BENCH / "eval_v22_mctsv2_sf3000.json").read_text(encoding="utf-8"))
    sf2800 = json.loads((BENCH / "eval_v21_mctsv2_sf2800.json").read_text(encoding="utf-8"))
    sf2600_1p = json.loads((BENCH / "eval_v21_1ply_sf2600.json").read_text(encoding="utf-8"))
    maia2600 = json.loads((BENCH / "eval_v21_0ply_maia2600.json").read_text(encoding="utf-8"))
    sf2400_0p = json.loads((BENCH / "eval_v21_0ply_k4_sf2400.json").read_text(encoding="utf-8"))
    puz_data = json.loads((BENCH / "bench_v21_puzzles_500.json").read_text(encoding="utf-8"))
    puz_k4 = next(r for r in puz_data["results"] if r["mode"] == "loops_4")

    arl2_mcts_avg = (sf3000["est_elo"] + sf3100["est_elo"]) / 2.0  # 3067.75
    arl2_0s = sf2400_0p["est_elo"]  # 2434.9
    arl2_1p = sf2600_1p["est_elo"]  # 2747.2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), gridspec_kw={"width_ratios": [1.02, 1.18]})
    fig.patch.set_facecolor(BG)

    # --- Panel 1: Arl-1 Pro vs Arl-2 Pro Elo Jump ---
    groups = [
        "0-Search\n(Pure NN)",
        "Official Lichess\nBlitz BOT",
        "1-Ply\n(Zero MCTS)",
        "Rust MCTS\n(vs SF 19)",
    ]
    x = np.arange(len(groups))
    w = 0.34

    # Draw pairs for groups 0, 1, 3 and single centered bar for group 2 (1-Ply)
    pair_indices = [0, 1, 3]
    a1_vals = [2009.0, 2378.0, 2938.0]
    a2_vals = [arl2_0s, 2639.0, arl2_mcts_avg]
    deltas = [arl2_0s - 2009.0, 2639.0 - 2378.0, arl2_mcts_avg - 2938.0]

    px = np.array(pair_indices, dtype=float)
    b1 = ax1.bar(px - w / 2, a1_vals, width=w, color=SLATE_BAR, edgecolor="#64748B", linewidth=0.8, label="Arl-1 Pro (25.8M)")
    b2 = ax1.bar(px + w / 2, a2_vals, width=w, color=GOLD, edgecolor=GOLD_SOFT, linewidth=0.8, label="Arl-2 Pro (41.6M)")
    b3 = ax1.bar([2.0], [arl2_1p], width=w, color=GOLD, edgecolor=GOLD_SOFT, linewidth=0.8)

    for bar in b1:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 22,
            f"{int(round(h)):,}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#CBD5E1",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor=PANEL, edgecolor="none", alpha=0.88),
        )

    for i, bar in enumerate(b2):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 22,
            f"{int(round(h)):,}",
            ha="center",
            va="bottom",
            fontsize=9.1,
            color=GOLD_SOFT,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor=PANEL, edgecolor="none", alpha=0.88),
        )
        delta_txt = f"+{int(round(deltas[i]))}"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 102,
            delta_txt,
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#86EFAC",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#14532D", edgecolor=GREEN, linewidth=0.8),
        )

    ax1.text(b3[0].get_x() + b3[0].get_width() / 2, arl2_1p + 22, f"{int(round(arl2_1p)):,}", ha="center", va="bottom", fontsize=9.1, color=GOLD_SOFT, fontweight="bold")
    ax1.text(b3[0].get_x() + b3[0].get_width() / 2, 1690, "Arl-2\nonly", ha="center", va="bottom", fontsize=8.0, color=BG, fontweight="bold")

    ax1.axhline(2600, color=CYAN, linestyle="--", linewidth=1.1, alpha=0.85)
    ax1.text(-0.46, 2618, "Maia3-79M (2600)", fontsize=8.0, color="#7DD3FC", fontweight="bold")
    ax1.axhline(3000, color=GREEN, linestyle=":", linewidth=1.2, alpha=0.9)
    ax1.text(-0.46, 3018, "Stockfish 19 (3000)", fontsize=8.0, color="#86EFAC", fontweight="bold")

    ax1.set_title("Arl-1 Pro vs Arl-2 Pro Elo Jump", fontsize=13.5, fontweight="bold", color=TEXT, pad=14)
    ax1.set_ylabel("Elo Rating (Verified Official / Paired Suites)", fontsize=10.2, color=MUTED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.9, color=TEXT)
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(1600, 3360)
    ax1.grid(axis="y", color=BORDER, linewidth=0.7, alpha=0.65)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9.0)

    # --- Panel 2: Arl-2 Pro Official W/D/L Match Results + 500 Puzzles ---
    rows = [
        ("500 Puzzles (0-Search K=4)", "puzzle", puz_k4),
        ("SF 19 Elo 2400 (0-Search K=4)", "match", sf2400_0p),
        ("Maia3-79M 2600 (0-Search)", "match", maia2600),
        ("SF 19 Elo 2600 (1-Ply)", "match", sf2600_1p),
        ("SF 19 Elo 2800 (MCTS v2)", "match", sf2800),
        ("SF 19 Elo 3000 (MCTS v2.2)", "match", sf3000),
        ("SF 19 Elo 3100 (MCTS v2.2)", "match", sf3100),
    ]

    y = np.arange(len(rows))
    m_labels = [r[0] for r in rows]

    for idx, (lbl, kind, d) in enumerate(rows):
        if kind == "puzzle":
            solved = float(d["solved_pct"])
            unsolved = 100.0 - solved
            ax2.barh(idx, solved, color=CYAN, edgecolor=PANEL, height=0.60)
            ax2.barh(idx, unsolved, left=solved, color="#334155", edgecolor=PANEL, height=0.60)
            txt = f"{solved:.1f}% solved ({d['first_move_pct']:.1f}% 1st)"
            ax2.text(102.0, idx, txt, va="center", ha="left", fontsize=8.4, fontweight="bold", color="#BAE6FD")
        else:
            n = d["games"]
            wp = 100.0 * d["wins"] / n
            dp = 100.0 * d["draws"] / n
            lp = 100.0 * d["losses"] / n
            ax2.barh(idx, wp, color=GREEN, edgecolor=PANEL, height=0.60)
            ax2.barh(idx, dp, left=wp, color=AMBER, edgecolor=PANEL, height=0.60)
            ax2.barh(idx, lp, left=wp + dp, color=RED, edgecolor=PANEL, height=0.60)
            txt = f"{d['score_pct']:.0f}%  ({d['wins']}W-{d['draws']}D-{d['losses']}L)"
            ax2.text(102.0, idx, txt, va="center", ha="left", fontsize=8.5, fontweight="bold", color=TEXT)

    ax2.set_title("Arl-2 Pro (41.6M) Official Benchmark Results", fontsize=13.5, fontweight="bold", color=TEXT, pad=14)
    ax2.set_xlabel("Score % (10-Game Paired Matches / 500 Held-Out Puzzles)", fontsize=10.2, color=MUTED)
    ax2.set_yticks(y)
    ax2.set_yticklabels(m_labels, fontsize=8.9, color=TEXT)
    ax2.set_xlim(0, 146)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.grid(axis="x", color=BORDER, linewidth=0.7, alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        handles=[
            Patch(color=GREEN, label="Win"),
            Patch(color=AMBER, label="Draw"),
            Patch(color=RED, label="Loss"),
            Patch(color=CYAN, label="Puzzle Solved"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.36, -0.15),
        ncol=4,
        frameon=False,
        fontsize=8.6,
    )

    fig.suptitle(
        "PayTrizz Research  |  Arl-2 Pro (41.6M) Verified Benchmarks (RTX 4060 Laptop GPU)",
        fontsize=15.3,
        fontweight="bold",
        color=GOLD_SOFT,
        y=0.96,
    )
    fig.subplots_adjust(left=0.068, right=0.975, top=0.835, bottom=0.22, wspace=0.44)

    out = ASSETS / "arl2_benchmarks.png"
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)
    print(f"[Asset] Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def _load_sf3100_win_game() -> chess.pgn.Game:
    pgn_path = BENCH / "eval_v22_mctsv2_sf3100.pgn"
    with pgn_path.open("r", encoding="utf-8") as f:
        idx = 0
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            idx += 1
            if idx == 7:
                return g
    raise RuntimeError("Could not find Game #7 in eval_v22_mctsv2_sf3100.pgn")


def _render_board_rgb(board: chess.Board, last_mv: chess.Move | None, size_px: int) -> Image.Image:
    check_sq = board.king(board.turn) if board.is_check() else None
    fill_map = {check_sq: "#DC2626"} if check_sq is not None else {}
    svg = chess.svg.board(
        board,
        size=size_px,
        lastmove=last_mv,
        fill=fill_map,
        coordinates=True,
        colors={
            "square light": "#E6D8B8",
            "square dark": "#5D7A68",
            "square light lastmove": "#E5D36A",
            "square dark lastmove": "#A5A83A",
        },
    )
    return _render_svg_to_pil(svg, size_px)


def generate_sf3100_win_gif() -> tuple[Path, chess.Board, chess.Move]:
    game = _load_sf3100_win_game()
    moves = list(game.mainline_moves())
    board = game.board()

    board_px = 400
    W, H = 460, 546

    f_hdr = _load_font(16, bold=True)
    f_sub = _load_font(12, bold=False)
    f_mv = _load_font(16, bold=True)
    f_tag = _load_font(12, bold=True)

    frames: list[Image.Image] = []
    durations: list[int] = []

    def make_frame(b: chess.Board, last_mv: chess.Move | None, label: str, sub_lbl: str, is_mate: bool = False) -> Image.Image:
        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, W, 4], fill=GOLD)

        d.text((22, 16), "Arl-2 Pro  vs  Stockfish 19 (Elo 3100)", font=f_hdr, fill=TEXT)
        d.text((22, 40), "Rust Hybrid MCTS v2.2  |  Caro-Kann  |  Result: 1-0", font=f_sub, fill=GOLD_SOFT)

        b_img = _render_board_rgb(b, last_mv, board_px)
        bx = (W - board_px) // 2
        by = 68
        d.rectangle([bx - 2, by - 2, bx + board_px + 2, by + board_px + 2], outline=GOLD if is_mate else BORDER, width=2)
        canvas.paste(b_img, (bx, by))

        fy = by + board_px + 14
        badge_bg = "#14532D" if is_mate else CARD
        badge_bd = GREEN if is_mate else BORDER
        d.rounded_rectangle([22, fy, W - 22, fy + 48], radius=8, fill=badge_bg, outline=badge_bd, width=1)
        d.text((36, fy + 13), label, font=f_mv, fill=TEXT if not is_mate else "#BBF7D0")
        sw = d.textlength(sub_lbl, font=f_tag)
        d.text((W - 36 - sw, fy + 16), sub_lbl, font=f_tag, fill=GOLD_SOFT if not is_mate else "#86EFAC")
        return canvas

    frames.append(make_frame(board, None, "Start Position", "paytrizz.com"))
    durations.append(700)

    total = len(moves)
    last_mv = moves[-1]
    for i, mv in enumerate(moves):
        mnum = (i // 2) + 1
        san = board.san(mv)
        is_white = board.turn == chess.WHITE
        board.push(mv)
        is_mate = board.is_checkmate()
        mv_txt = f"{mnum}. {san}" if is_white else f"{mnum}... {san}"
        if is_mate:
            lbl = f"{mv_txt}  CHECKMATE!"
            sub = "Arl-2 Pro Wins (1-0)"
            dur = 3000
        else:
            lbl = f"Move {mv_txt}"
            sub = "White: Arl-2 Pro" if is_white else "Black: SF19-3100"
            dur = 260 if i >= total - 10 else 120
        frames.append(make_frame(board, mv, lbl, sub, is_mate=is_mate))
        durations.append(dur)

    out = ASSETS / "arl2_pro_vs_sf3100_win.gif"
    for n_colors in (128, 96, 64):
        palette_src = frames[-1].quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
        q_frames = [fr.quantize(palette=palette_src, dither=Image.Dither.NONE) for fr in frames]
        q_frames[0].save(
            out,
            save_all=True,
            append_images=q_frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        size_mb = out.stat().st_size / (1024 * 1024)
        print(f"[Asset] Saved {out} ({size_mb:.2f} MB, {len(q_frames)} frames, colors={n_colors})")
        if size_mb <= 3.5:
            break

    return out, board, last_mv


def generate_cover_banner(banner_path: Path) -> Path:
    W, H = 1600, 1000
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas, "RGBA")
    _draw_board_motif(draw, W, H, start_x=960, sq=72)

    for x in range(860, 1260):
        t = max(0.0, min(1.0, (1260 - x) / 400.0))
        draw.line([(x, 0), (x, H)], fill=(11, 17, 32, int(255 * t)))
    draw.rectangle([0, 0, 860, H], fill=(11, 17, 32, 255))

    draw.rectangle([0, 0, W, 8], fill=GOLD)
    draw.rectangle([0, H - 3, W, H], fill=BORDER)

    f_hdr = _load_font(20, bold=True)
    f_sub_hdr = _load_font(18, bold=False)
    draw.text((88, 66), "PAYTRIZZ RESEARCH", font=f_hdr, fill=GOLD_SOFT)
    draw.text((318, 67), "|   OPEN-WEIGHTS MODEL RELEASE   |   2026", font=f_sub_hdr, fill=MUTED)

    # Embed scaled banner centered vertically with crisp framed border
    banner = Image.open(banner_path).convert("RGB")
    banner = banner.crop((0, 5, banner.width, banner.height - 2))
    target_w = 1424
    target_h = int(banner.height * (target_w / banner.width))
    banner_rs = banner.resize((target_w, target_h), Image.Resampling.LANCZOS)
    bx = (W - target_w) // 2
    by = 202
    draw.rectangle([bx - 3, by - 3, bx + target_w + 3, by + target_h + 3], fill=PANEL, outline=BORDER, width=2)
    draw.rectangle([bx - 3, by - 3, bx + target_w + 3, by + 3], fill=GOLD)
    canvas.paste(banner_rs, (bx, by))

    # Bottom technical spec strip
    specs = [
        ("PARAMETERS", "41,615,189 (41.62M)"),
        ("TRAINING DATA", "200.2M Positions (BF16)"),
        ("ENGINE BACKEND", "Rust Hybrid MCTS v2.2"),
        ("WEIGHTS & LICENSE", "FP32 SafeTensors | Apache-2.0"),
    ]
    sw, sh, gap = 338, 112, 24
    sx0, sy0 = 88, 764
    f_k = _load_font(15, bold=True)
    f_v = _load_font(19, bold=True)
    for i, (k, v) in enumerate(specs):
        x0 = sx0 + i * (sw + gap)
        draw.rounded_rectangle([x0, sy0, x0 + sw, sy0 + sh], radius=12, fill=CARD, outline=BORDER, width=1)
        draw.rounded_rectangle([x0, sy0, x0 + sw, sy0 + 4], radius=2, fill=GOLD if i % 2 == 0 else CYAN)
        draw.text((x0 + 24, sy0 + 24), k, font=f_k, fill=MUTED)
        draw.text((x0 + 24, sy0 + 58), v, font=f_v, fill=TEXT)

    draw.text((88, H - 56), "github.com/Paytrizz-Research/Arl-2   |   huggingface.co/PaytrizzResearch/Arl-2", font=_load_font(17), fill=MUTED)
    tag = "paytrizz.com"
    tw = draw.textlength(tag, font=_load_font(18, bold=True))
    draw.text((W - 88 - tw, H - 56), tag, font=_load_font(18, bold=True), fill=GOLD_SOFT)

    out = COVERS / "arl2_cover_banner_16x10.png"
    canvas.save(out, format="PNG", optimize=True)
    print(f"[Cover] Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def generate_cover_benchmarks(chart_path: Path) -> Path:
    W, H = 1600, 1000
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas, "RGBA")

    draw.rectangle([0, 0, W, 8], fill=GOLD)
    draw.rectangle([0, H - 3, W, H], fill=BORDER)

    draw.text((76, 52), "PAYTRIZZ RESEARCH  |  BENCHMARK REPORT", font=_load_font(18, bold=True), fill=GOLD_SOFT)
    draw.text((76, 86), "Arl-2 Pro: Verified Elo Scaling & Match Suite", font=_load_font(38, bold=True), fill=TEXT)

    chart = Image.open(chart_path).convert("RGB")
    target_w = 1480
    target_h = int(chart.height * (target_w / chart.width))
    chart_rs = chart.resize((target_w, target_h), Image.Resampling.LANCZOS)
    cx = (W - target_w) // 2
    cy = 186
    draw.rounded_rectangle([cx - 4, cy - 4, cx + target_w + 4, cy + target_h + 4], radius=14, fill=PANEL, outline=BORDER, width=2)
    canvas.paste(chart_rs, (cx, cy))

    # Footer caption
    draw.rounded_rectangle([76, 874, W - 76, 944], radius=10, fill=CARD, outline=BORDER, width=1)
    draw.text(
        (104, 896),
        "RTX 4060 Laptop GPU (CUDA Graph B=32, ~1,570 NPS)   |   All match JSON & PGN artifacts published openly under Apache-2.0",
        font=_load_font(18, bold=False),
        fill="#CBD5E1",
    )
    tag = "paytrizz.com"
    tw = draw.textlength(tag, font=_load_font(18, bold=True))
    draw.text((W - 104 - tw, 896), tag, font=_load_font(18, bold=True), fill=GOLD_SOFT)

    out = COVERS / "arl2_cover_benchmarks_16x10.png"
    canvas.save(out, format="PNG", optimize=True)
    print(f"[Cover] Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def generate_cover_checkmate(final_board: chess.Board, last_mv: chess.Move) -> Path:
    W, H = 1600, 1000
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Subtle decorative chessboard motif behind left column edge
    _draw_board_motif(draw, W, H, start_x=740, sq=64)
    for x in range(680, 960):
        t = max(0.0, min(1.0, (960 - x) / 280.0))
        draw.line([(x, 0), (x, H)], fill=(11, 17, 32, int(255 * t)))
    draw.rectangle([0, 0, 680, H], fill=(11, 17, 32, 255))

    draw.rectangle([0, 0, W, 8], fill=GOLD)
    draw.rectangle([0, H - 3, W, H], fill=BORDER)

    # Left editorial panel
    eyebrow = "GAME #7  |  CARO-KANN  |  RESULT: 1-0"
    f_ey = _load_font(16, bold=True)
    ew = draw.textlength(eyebrow, font=f_ey)
    draw.rounded_rectangle([84, 128, 84 + ew + 34, 166], radius=18, fill=(34, 197, 94, 30), outline=GREEN, width=1)
    draw.text((101, 138), eyebrow, font=f_ey, fill="#86EFAC")

    draw.text((84, 198), "Arl-2 Pro", font=_load_font(68, bold=True), fill=TEXT)
    draw.text((84, 276), "1-0 vs Stockfish 19", font=_load_font(44, bold=True), fill=GOLD)
    draw.text((84, 334), "Elo 3100  (UCI_LimitStrength)", font=_load_font(28, bold=False), fill="#CBD5E1")

    # Highlight checkmate box
    draw.rounded_rectangle([84, 412, 720, 504], radius=14, fill="#14532D", outline=GREEN, width=2)
    draw.text((114, 428), "101. Ra6#  CHECKMATE", font=_load_font(34, bold=True), fill="#BBF7D0")
    draw.text((114, 470), "201 plies converted with Rust Hybrid MCTS v2.2 & Syzygy", font=_load_font(17, bold=False), fill="#86EFAC")

    # 3 clean spec pills stacked below
    items = [
        ("SEARCH ENGINE", "Rust Hybrid MCTS v2.2 + CUDA Graph B=32"),
        ("EST. VS SF 19", "~3,068 Elo (3000: 60%  |  3100: 45%)"),
        ("OFFICIAL LICHESS", "BOT Arl2Pro  |  2,639 Blitz (+261 vs Arl-1)"),
    ]
    fy = 548
    for k, v in items:
        draw.rounded_rectangle([84, fy, 720, fy + 82], radius=12, fill=CARD, outline=BORDER, width=1)
        draw.rounded_rectangle([84, fy, 90, fy + 82], radius=3, fill=GOLD)
        draw.text((112, fy + 16), k, font=_load_font(14, bold=True), fill=MUTED)
        draw.text((112, fy + 42), v, font=_load_font(22, bold=True), fill=TEXT)
        fy += 98

    draw.text((84, H - 64), "PAYTRIZZ RESEARCH   |   paytrizz.com", font=_load_font(18, bold=True), fill=GOLD_SOFT)

    # Right side: large crisp 101. Ra6# checkmate board (680x680)
    board_px = 680
    b_img = _render_board_rgb(final_board, last_mv, board_px)
    bx = 824
    by = 148
    draw.rounded_rectangle([bx - 12, by - 12, bx + board_px + 12, by + board_px + 12], radius=16, fill=PANEL, outline=GOLD, width=3)
    canvas.paste(b_img, (bx, by))

    cap = "Final Position: 101. Ra6# (White: Arl-2 Pro  |  Black: Stockfish 19 Elo 3100)"
    f_cap = _load_font(17, bold=False)
    cw = draw.textlength(cap, font=f_cap)
    draw.text((bx + (board_px - cw) / 2, by + board_px + 28), cap, font=f_cap, fill="#CBD5E1")

    out = COVERS / "arl2_cover_checkmate_16x10.png"
    canvas.save(out, format="PNG", optimize=True)
    print(f"[Cover] Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    COVERS.mkdir(parents=True, exist_ok=True)

    banner_path = generate_banner()
    chart_path = generate_benchmark_chart()
    _, final_board, last_mv = generate_sf3100_win_gif()

    generate_cover_banner(banner_path)
    generate_cover_benchmarks(chart_path)
    generate_cover_checkmate(final_board, last_mv)


if __name__ == "__main__":
    main()
