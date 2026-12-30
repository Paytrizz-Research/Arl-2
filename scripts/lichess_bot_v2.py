"""Native Lichess Bot runner for Arl-2 Pro (PayTrizz Research).

Powered by:
  - Arl-2 Pro v2.1 (41.6M Looped Chessformer, 200.2M positions)
  - Hybrid Rust MCTS v2.2 (arl2_mcts_rs, Static CUDA Graph B=32, MLH, Mate-Solver)
  - Local Syzygy 3-4-5 piece tablebase + optional Lichess 6-7 piece online tablebase
  - Optional Polyglot GM opening book (.bin)

Quick start:
  python scripts/lichess_bot_v2.py --check-only
  python scripts/lichess_bot_v2.py --auto-match --rated --match-speed blitz
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import chess
import chess.polyglot
import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.search.mcts_v2 import (  # noqa: E402
    Arl2GPUEvaluator,
    Arl2HybridMCTS,
    MCTS2Config,
    RUST_MCTS_V2_AVAILABLE,
)

LICHESS_API = "https://lichess.org"
LICHESS_TABLEBASE_API = "https://tablebase.lichess.ovh/standard"
TOKEN_CANDIDATES = (ROOT / ".lichess_token",)


def _default_checkpoint() -> str:
    for candidate in (
        ROOT / "checkpoints" / "arl2_pro_v21_anneal" / "best.pt",
        ROOT / "checkpoints" / "arl2_pro_v21" / "best.pt",
        ROOT / "checkpoints" / "arl2_pro_v2" / "best.pt",
    ):
        if candidate.exists():
            return str(candidate)
    return str(ROOT / "checkpoints" / "arl2_pro_v21_anneal" / "best.pt")


def _default_opening_book() -> str:
    candidate = ROOT / "tools" / "books" / "opening.bin"
    return str(candidate)


def _default_syzygy_dir() -> str:
    candidate = ROOT / "tools" / "syzygy"
    return str(candidate)


def load_token(cli_token: str | None = None) -> str:
    """Resolve Lichess OAuth token without printing it."""
    if cli_token and cli_token.strip():
        return cli_token.strip()
    for env_name in ("LICHESS_TOKEN", "LICHESS_BOT_TOKEN"):
        env_tok = os.environ.get(env_name, "").strip()
        if env_tok:
            return env_tok
    for path in TOKEN_CANDIDATES:
        if path.exists():
            tok = path.read_text(encoding="utf-8-sig").lstrip("\ufeff").strip()
            if tok:
                return tok
    raise SystemExit(
        "Missing Lichess API token! Provide --token, set LICHESS_TOKEN / LICHESS_BOT_TOKEN, "
        f"or save your lip_... token to {TOKEN_CANDIDATES[0]}"
    )


def should_accept_challenge(
    challenge: dict[str, Any],
    *,
    allowed_speeds: set[str],
    accept_bots: bool = True,
    accept_rated: bool = True,
    active_games: int = 0,
    max_games: int = 1,
    bot_id: str | None = None,
) -> tuple[bool, str | None]:
    """Return (accept, decline_reason) for an incoming Lichess challenge payload."""
    challenger = challenge.get("challenger") or {}
    challenger_id = str(challenger.get("id") or "").lower()
    if bot_id and challenger_id == bot_id.lower():
        return False, "generic"

    if active_games >= max_games:
        return False, "later"

    variant_key = str((challenge.get("variant") or {}).get("key") or "").lower()
    if variant_key != "standard":
        return False, "variant"

    speed = str(challenge.get("speed") or "").lower()
    if speed not in allowed_speeds:
        return False, "timeControl"

    is_rated = bool(challenge.get("rated", False))
    if is_rated and not accept_rated:
        return False, "casual"

    challenger_title = str(challenger.get("title") or "").upper()
    if challenger_title == "BOT" and not accept_bots:
        return False, "noBot"

    return True, None


def select_matchmaking_candidates(
    bots: list[dict[str, Any]],
    *,
    speed: str,
    min_elo: int,
    max_elo: int,
    bot_id: str,
    cooldown_ids: set[str],
) -> list[tuple[str, int]]:
    """Filter online Lichess BOTs into shuffled (username, rating) candidates."""
    sp = speed.lower()
    me = bot_id.lower()
    cd = {c.lower() for c in cooldown_ids}
    established: list[tuple[str, int]] = []
    provisional: list[tuple[str, int]] = []
    for b in bots:
        bid = str(b.get("id") or b.get("username") or "").lower()
        uname = str(b.get("username") or b.get("id") or "")
        if not bid or not uname or bid == me or bid in cd:
            continue
        if b.get("disabled") or b.get("tosViolation"):
            continue
        perf = (b.get("perfs") or {}).get(sp) or {}
        rating = perf.get("rating")
        if not isinstance(rating, int) or isinstance(rating, bool):
            continue
        if not (min_elo <= rating <= max_elo):
            continue
        if perf.get("prov"):
            provisional.append((uname, rating))
        else:
            established.append((uname, rating))
    random.shuffle(established)
    random.shuffle(provisional)
    return established + provisional


def _default_clock_for_speed(speed: str) -> tuple[int, int]:
    sp = speed.lower()
    if sp == "rapid":
        return 600, 0
    if sp == "bullet":
        return 60, 1
    return 180, 2


def rebuild_board(initial_fen: str, moves_str: str) -> chess.Board:
    """Rebuild chess.Board preserving move stack for repetition detection."""
    if not initial_fen or initial_fen == "startpos":
        board = chess.Board()
    else:
        board = chess.Board(initial_fen)
    if moves_str.strip():
        for uci in moves_str.strip().split():
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                raise ValueError(f"Illegal move in stream: {uci} on FEN {board.fen()}")
            board.push(mv)
    return board


def probe_opening_book(
    reader: chess.polyglot.MemoryMappedReader | None,
    board: chess.Board,
    max_ply: int = 16,
    *,
    rng: random.Random | None = None,
) -> chess.Move | None:
    """Probe Polyglot .bin opening book with weighted top-3 selection for variety."""
    if reader is None or board.ply() >= max_ply:
        return None
    try:
        entries = [e for e in reader.find_all(board) if e.move in board.legal_moves]
    except Exception:
        return None
    if not entries:
        return None
    entries.sort(key=lambda e: int(e.weight), reverse=True)
    top_weight = max(1, int(entries[0].weight))
    pool = [e for e in entries[:3] if int(e.weight) >= 0.25 * top_weight]
    if not pool:
        return entries[0].move
    weights = [max(1, int(e.weight)) for e in pool]
    chooser = rng if rng is not None else random
    chosen = chooser.choices(pool, weights=weights, k=1)[0]
    return chosen.move


def probe_online_tb(
    client: httpx.Client | None,
    board: chess.Board,
    remaining_ms: int,
    *,
    timeout_s: float = 0.45,
) -> chess.Move | None:
    """Probe Lichess online 6-7 piece tablebase with strict timeout fallback."""
    if client is None or remaining_ms < 10_000:
        return None
    n_pieces = len(board.piece_map())
    if n_pieces < 6 or n_pieces > 7:
        return None
    try:
        resp = client.get(
            LICHESS_TABLEBASE_API,
            params={"fen": board.fen()},
            timeout=timeout_s,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        moves = data.get("moves") or []
        if not moves:
            return None
        root_cat = str(data.get("category") or "").lower()
        top = moves[0]
        uci = str(top.get("uci") or "")
        if not uci:
            return None
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            return None
        if root_cat in {"win", "maybe-win"}:
            tmp = board.copy(stack=True)
            tmp.push(mv)
            if tmp.is_stalemate() or tmp.is_insufficient_material() or tmp.is_repetition(3):
                return None
        return mv
    except Exception:
        return None


def compute_time_budget_ms(
    remaining_ms: int,
    inc_ms: int,
    ply: int,
    *,
    move_overhead_ms: int = 450,
    max_move_time_ms: int = 4500,
    default_max_sims: int = 12000,
) -> tuple[float, float, int]:
    """Compute (budget_ms, hard_max_ms, max_sims) for Hybrid MCTS v2.2."""
    rem = max(0, int(remaining_ms))
    inc = max(0, int(inc_ms))
    overhead = max(0, int(move_overhead_ms))
    cap = max(200, int(max_move_time_ms))

    if rem <= 2500:
        hard_max = float(max(60, min(200, rem - 50 if rem > 110 else rem)))
        budget = float(min(120.0, hard_max))
        return budget, hard_max, min(default_max_sims, 128)
    if rem <= 6000:
        hard_max = float(max(120, min(450, rem - overhead if rem > overhead + 120 else int(rem * 0.4))))
        budget = float(min(250.0, hard_max))
        return budget, hard_max, min(default_max_sims, 320)

    moves_to_go = max(14, 42 - max(0, int(ply)) // 2)
    avail = max(150.0, float(rem - overhead))
    base = avail / float(moves_to_go) + 0.72 * float(inc)
    budget_cap = min(float(cap), avail * 0.16)
    budget = max(150.0, min(budget_cap, base))
    hard_cap = min(float(cap) * 1.6, avail * 0.28, budget * 1.85)
    hard_max = max(budget, hard_cap)
    return round(budget, 1), round(hard_max, 1), int(default_max_sims)


def compute_contempt(opp_rating: int | None) -> float:
    """Dynamic contempt based on opponent's Lichess rating."""
    if opp_rating is None:
        return 0.03
    if opp_rating < 2550:
        return 0.08
    if opp_rating <= 2900:
        return 0.02
    return -0.03


class LichessBotV2Runner:
    def __init__(
        self,
        *,
        token: str,
        checkpoint_path: str | Path,
        opening_book_path: str | Path | None = None,
        book_max_ply: int = 16,
        syzygy_dir: str | Path | None = None,
        online_tb: bool = True,
        ponder: bool = False,
        max_sims: int = 12000,
        batch_size: int = 32,
        cpuct: float = 1.75,
        policy_temp: float = 1.35,
        uncertainty_beta: float = 2.0,
        mlh_weight: float = 0.015,
        mate_solver_nodes: int = 4000,
        root_loops: int = 4,
        leaf_loops: int = 2,
        use_cuda_graph: bool = True,
        move_overhead_ms: int = 450,
        max_move_time_ms: int = 4500,
        allowed_speeds: set[str] | None = None,
        accept_bots: bool = True,
        accept_rated: bool = True,
        max_games: int = 1,
        device: str | None = None,
        auto_match: bool = False,
        target_min_elo: int = 2300,
        target_max_elo: int = 2950,
        match_speed: str = "blitz",
        match_interval: int = 6,
        match_limit: int = 0,
        match_clock_limit: int | None = None,
        match_clock_increment: int | None = None,
        match_rated: bool = True,
    ) -> None:
        self.token = token
        self.checkpoint_path = Path(checkpoint_path)
        self.opening_book_path = Path(opening_book_path) if opening_book_path else None
        self.book_max_ply = max(0, int(book_max_ply))
        self.syzygy_dir = Path(syzygy_dir) if syzygy_dir else None
        self.online_tb = bool(online_tb)
        self.ponder = bool(ponder)
        self.max_sims = int(max_sims)
        self.batch_size = int(batch_size)
        self.cpuct = float(cpuct)
        self.policy_temp = float(policy_temp)
        self.uncertainty_beta = float(uncertainty_beta)
        self.mlh_weight = float(mlh_weight)
        self.mate_solver_nodes = int(mate_solver_nodes)
        self.root_loops = int(root_loops)
        self.leaf_loops = int(leaf_loops)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.move_overhead_ms = int(move_overhead_ms)
        self.max_move_time_ms = int(max_move_time_ms)
        self.allowed_speeds = allowed_speeds or {"bullet", "blitz", "rapid", "classical"}
        self.accept_bots = bool(accept_bots)
        self.accept_rated = bool(accept_rated)
        self.max_games = max(1, int(max_games))
        self.device = device
        self.auto_match = bool(auto_match)
        self.target_min_elo = int(target_min_elo)
        self.target_max_elo = int(target_max_elo)
        self.match_speed = match_speed.lower()
        self.match_interval = max(3, int(match_interval))
        self.match_limit = max(0, int(match_limit))
        def_lim, def_inc = _default_clock_for_speed(self.match_speed)
        self.match_clock_limit = def_lim if match_clock_limit is None else int(match_clock_limit)
        self.match_clock_increment = def_inc if match_clock_increment is None else int(match_clock_increment)
        self.match_rated = bool(match_rated)

        self._headers = {"Authorization": f"Bearer {self.token}"}
        self._client = httpx.Client(base_url=LICHESS_API, headers=self._headers, timeout=15.0)
        self._tb_client = httpx.Client(timeout=0.45) if self.online_tb else None
        self._stop_event = threading.Event()
        self._engine_lock = threading.Lock()
        self._games_lock = threading.Lock()
        self._active_games: set[str] = set()
        self._pending_lock = threading.Lock()
        self._pending_challenge_id: str | None = None
        self._pending_challenge_done = threading.Event()
        self._no_bot_blacklist: set[str] = set()
        self._cooldown: dict[str, float] = {}

        self._stats_lock = threading.Lock()
        self._games_completed = 0
        self._wins = 0
        self._draws = 0
        self._losses = 0

        self.bot_id = ""
        self.bot_username = ""
        self.evaluator: Arl2GPUEvaluator | None = None
        self.mcts: Arl2HybridMCTS | None = None
        self.book_reader: chess.polyglot.MemoryMappedReader | None = None

    def close(self) -> None:
        self._stop_event.set()
        if self.mcts is not None:
            try:
                self.mcts.wait_ponder(0.3)
            except Exception:
                pass
            try:
                self.mcts.close()
            except Exception:
                pass
        if self.book_reader is not None:
            try:
                self.book_reader.close()
            except Exception:
                pass
            self.book_reader = None
        if self._tb_client is not None:
            try:
                self._tb_client.close()
            except Exception:
                pass
            self._tb_client = None
        try:
            self._client.close()
        except Exception:
            pass

    def get_account(self) -> dict[str, Any]:
        resp = self._client.get("/api/account")
        resp.raise_for_status()
        return resp.json()

    def upgrade_to_bot(self) -> dict[str, Any]:
        resp = self._client.post("/api/bot/account/upgrade")
        if resp.status_code >= 400:
            raise RuntimeError(f"Upgrade failed ({resp.status_code}): {resp.text}")
        return resp.json() if resp.content else {"ok": True}

    def send_challenge(
        self,
        username: str,
        *,
        clock_limit: int = 180,
        clock_increment: int = 2,
        rated: bool = True,
        color: str = "random",
    ) -> dict[str, Any]:
        data = {
            "rated": "true" if rated else "false",
            "clock.limit": str(int(clock_limit)),
            "clock.increment": str(int(clock_increment)),
            "color": color,
            "variant": "standard",
        }
        resp = self._client.post(f"/api/challenge/{username}", data=data)
        if resp.status_code == 429:
            raise RuntimeError("HTTP 429 Rate limited by Lichess")
        if resp.status_code >= 400:
            raise RuntimeError(f"Challenge failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def fetch_online_bots(self, limit: int | None = None) -> list[dict[str, Any]]:
        bots: list[dict[str, Any]] = []
        url = f"/api/bot/online?nb={int(limit)}" if (limit is not None and limit > 0) else "/api/bot/online"
        with self._client.stream("GET", url, timeout=25.0) as resp:
            if resp.status_code == 429:
                raise RuntimeError("HTTP 429 Rate limited by Lichess")
            if resp.status_code >= 400:
                raise RuntimeError(f"Online bots fetch failed ({resp.status_code})")
            for raw in resp.iter_lines():
                line = raw.strip()
                if not line:
                    continue
                try:
                    bots.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return bots

    def cancel_challenge(self, challenge_id: str) -> None:
        try:
            self._client.post(f"/api/challenge/{challenge_id}/cancel")
        except Exception:
            pass

    def load_engine(self) -> None:
        if self.mcts is not None:
            return
        if not RUST_MCTS_V2_AVAILABLE:
            raise RuntimeError(
                "Native Rust MCTS v2 ('arl2_mcts_rs') is not installed. "
                "Build it with `cd rust_mcts_v2 && maturin develop --release`."
            )

        print(f"[Arl-2 Bot] Loading checkpoint: {self.checkpoint_path}", flush=True)
        self.evaluator = Arl2GPUEvaluator(
            self.checkpoint_path,
            device=self.device,
            use_bf16=True,
            use_cuda_graph=self.use_cuda_graph,
            graph_batch_size=self.batch_size,
            root_loops=self.root_loops,
            leaf_loops=self.leaf_loops,
        )

        syz_path: str | None = None
        if self.syzygy_dir is not None and self.syzygy_dir.exists() and any(self.syzygy_dir.glob("*.rtbw")):
            syz_path = str(self.syzygy_dir)

        cfg = MCTS2Config(
            simulations=self.max_sims,
            batch_size=self.batch_size,
            cpuct=self.cpuct,
            policy_temp=self.policy_temp,
            uncertainty_beta=self.uncertainty_beta,
            mlh_weight=self.mlh_weight,
            reuse_tree=True,
            smart_pruning=True,
            mate_solver_nodes=self.mate_solver_nodes,
            syzygy_path=syz_path,
        )
        self.mcts = Arl2HybridMCTS(self.evaluator, cfg)

        if self.opening_book_path is not None and self.opening_book_path.exists():
            try:
                self.book_reader = chess.polyglot.open_reader(str(self.opening_book_path))
                size_mb = self.opening_book_path.stat().st_size / (1024 * 1024)
                print(
                    f"[Arl-2 Bot] Opening book loaded: {self.opening_book_path.name} ({size_mb:.2f} MB, max_ply={self.book_max_ply})",
                    flush=True,
                )
            except Exception as exc:
                print(f"[Arl-2 Bot] Failed to open opening book (continuing without book): {exc}", flush=True)
                self.book_reader = None
        else:
            print("[Arl-2 Bot] Opening book disabled or not found.", flush=True)

        # Warm up CUDA Graph once so the first live game move has zero capture latency
        print("[Arl-2 Bot] Warming up Hybrid Rust MCTS v2.2 + CUDA Graph...", flush=True)
        t0 = time.perf_counter()
        warm = self.mcts.search(chess.Board(), simulations=64, time_budget_ms=0.0, max_time_ms=0.0)
        self.mcts.clear_tree()
        warm_ms = (time.perf_counter() - t0) * 1000.0
        syz_label = f"Syzygy({len(list(Path(syz_path).glob('*.rtbw')))})" if syz_path else "off"
        print(
            f"[Arl-2 Bot] Ready in {warm_ms:.0f}ms! Device={self.evaluator.device} | "
            f"CUDA-Graph={self.use_cuda_graph} (B={self.batch_size}) | "
            f"Loops=K{self.root_loops}/K{self.leaf_loops} | "
            f"WarmupNPS={int(warm.nps)} | {syz_label} | OnlineTB={self.online_tb} | "
            f"Ponder={self.ponder} | max_move_time={self.max_move_time_ms}ms",
            flush=True,
        )

    def _auto_match_loop(self) -> None:
        attempt_cooldown_sec = 75.0
        print(
            f"[AutoMatch] Enabled! speed={self.match_speed} "
            f"clock={self.match_clock_limit}+{self.match_clock_increment} "
            f"mode={'rated' if self.match_rated else 'casual'} "
            f"elo=[{self.target_min_elo}, {self.target_max_elo}] "
            f"limit={self.match_limit or 'unlimited'}",
            flush=True,
        )
        while not self._stop_event.is_set():
            with self._stats_lock:
                done_games = self._games_completed
            if self.match_limit > 0 and done_games >= self.match_limit:
                print(f"[AutoMatch] Reached match limit ({self.match_limit} games). Pausing matchmaking.", flush=True)
                return

            with self._games_lock:
                busy = len(self._active_games) >= self.max_games
            if busy:
                self._stop_event.wait(1.0)
                continue

            now = time.monotonic()
            with self._pending_lock:
                expired = [k for k, exp_ts in self._cooldown.items() if now >= exp_ts]
                for k in expired:
                    self._cooldown.pop(k, None)
                active_cd = set(self._cooldown.keys())

            try:
                bots = self.fetch_online_bots(500)
                candidates = select_matchmaking_candidates(
                    bots,
                    speed=self.match_speed,
                    min_elo=self.target_min_elo,
                    max_elo=self.target_max_elo,
                    bot_id=self.bot_id,
                    cooldown_ids=active_cd | self._no_bot_blacklist,
                )
                if not candidates:
                    wait_s = max(15.0, float(self.match_interval))
                    print(
                        f"[AutoMatch] No fresh online bots in [{self.target_min_elo}, {self.target_max_elo}] "
                        f"({self.match_speed}, scanned={len(bots)}, blacklisted={len(self._no_bot_blacklist)}). "
                        f"Retrying in {int(wait_s)}s...",
                        flush=True,
                    )
                    self._stop_event.wait(wait_s)
                    continue

                target_name, target_rating = candidates[0]
                with self._pending_lock:
                    self._cooldown[target_name.lower()] = time.monotonic() + attempt_cooldown_sec
                print(
                    f"[AutoMatch] Challenging BOT {target_name} ({self.match_speed} {target_rating}) "
                    f"[{self.match_clock_limit}+{self.match_clock_increment} {'rated' if self.match_rated else 'casual'}] "
                    f"(pool={len(candidates)}/{len(bots)})...",
                    flush=True,
                )
                with self._pending_lock:
                    self._pending_challenge_done.clear()
                    self._pending_challenge_id = None
                try:
                    ch = self.send_challenge(
                        target_name,
                        clock_limit=self.match_clock_limit,
                        clock_increment=self.match_clock_increment,
                        rated=self.match_rated,
                    )
                except Exception as ch_exc:
                    ch_msg = str(ch_exc)
                    if "100 games" in ch_msg or "bot.vsBot.day" in ch_msg:
                        self._no_bot_blacklist.add(target_name.lower())
                        print(f"[AutoMatch] {target_name} hit daily bot-vs-bot limit (blacklisted for session).", flush=True)
                        continue
                    raise
                cid = str(ch.get("id") or "")
                with self._pending_lock:
                    self._pending_challenge_id = cid or None

                if cid:
                    done = self._pending_challenge_done.wait(8.0)
                    with self._pending_lock:
                        still_pending = self._pending_challenge_id == cid
                        if still_pending:
                            self._pending_challenge_id = None
                    if not done and still_pending and not self._stop_event.is_set():
                        print(f"[AutoMatch] {target_name} did not respond in 8s, cancelling {cid}.", flush=True)
                        self.cancel_challenge(cid)

            except Exception as exc:
                msg = str(exc)
                if "429" in msg:
                    print("[AutoMatch] Rate limited (HTTP 429). Backing off 60s...", flush=True)
                    self._stop_event.wait(60.0)
                    continue
                print(f"[AutoMatch] Error: {msg}", flush=True)

            if not self._stop_event.is_set():
                with self._games_lock:
                    in_game = len(self._active_games) >= self.max_games
                if not in_game:
                    self._stop_event.wait(float(self.match_interval))

    def _post_chat(self, game_id: str, text: str) -> None:
        try:
            self._client.post(
                f"/api/bot/game/{game_id}/chat",
                data={"room": "player", "text": text},
            )
        except Exception as exc:
            print(f"[Game {game_id}] Chat error (ignored): {exc}", flush=True)

    def _make_move(self, game_id: str, move_uci: str) -> bool:
        for attempt in range(3):
            try:
                resp = self._client.post(f"/api/bot/game/{game_id}/move/{move_uci}")
                if resp.status_code == 200:
                    return True
                if resp.status_code == 400:
                    print(f"[Game {game_id}] Move {move_uci} rejected (400): {resp.text}", flush=True)
                    return False
                print(
                    f"[Game {game_id}] Move {move_uci} HTTP {resp.status_code} (attempt {attempt + 1}/3): {resp.text}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[Game {game_id}] Move {move_uci} error (attempt {attempt + 1}/3): {exc}",
                    flush=True,
                )
            time.sleep(0.25 * (attempt + 1))
        return False

    def _choose_and_play(
        self,
        game_id: str,
        initial_fen: str,
        state: dict[str, Any],
        our_color: chess.Color,
        opp_rating: int | None,
    ) -> None:
        status = str(state.get("status") or "started")
        if status != "started":
            return

        moves_str = str(state.get("moves") or "")
        try:
            board = rebuild_board(initial_fen, moves_str)
        except ValueError as exc:
            print(f"[Game {game_id}] Board sync error: {exc}", flush=True)
            return

        if board.is_game_over() or board.turn != our_color:
            return

        wtime = int(state.get("wtime", 60_000))
        btime = int(state.get("btime", 60_000))
        winc = int(state.get("winc", 0))
        binc = int(state.get("binc", 0))
        rem_ms = wtime if our_color == chess.WHITE else btime
        inc_ms = winc if our_color == chess.WHITE else binc
        our_clock_s = rem_ms / 1000.0

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return

        if len(legal_moves) == 1:
            mv = legal_moves[0]
            san = board.san(mv)
            print(
                f"[Game {game_id}] #{board.fullmove_number} [FORCED] {san} ({mv.uci()}) | clock={our_clock_s:.1f}s",
                flush=True,
            )
            self._make_move(game_id, mv.uci())
            return

        book_mv = probe_opening_book(self.book_reader, board, max_ply=self.book_max_ply)
        if book_mv is not None:
            san = board.san(book_mv)
            print(
                f"[Game {game_id}] #{board.fullmove_number} [BOOK] {san} ({book_mv.uci()}) | "
                f"ply={board.ply()} | clock={our_clock_s:.1f}s",
                flush=True,
            )
            self._make_move(game_id, book_mv.uci())
            return

        if self.online_tb and self._tb_client is not None:
            tb7_mv = probe_online_tb(self._tb_client, board, rem_ms)
            if tb7_mv is not None:
                san = board.san(tb7_mv)
                print(
                    f"[Game {game_id}] #{board.fullmove_number} [TB7] {san} ({tb7_mv.uci()}) | "
                    f"pieces={len(board.piece_map())} | clock={our_clock_s:.1f}s",
                    flush=True,
                )
                self._make_move(game_id, tb7_mv.uci())
                return

        assert self.mcts is not None
        contempt = compute_contempt(opp_rating)
        budget_ms, hard_max_ms, max_sims = compute_time_budget_ms(
            rem_ms,
            inc_ms,
            board.ply(),
            move_overhead_ms=self.move_overhead_ms,
            max_move_time_ms=self.max_move_time_ms,
            default_max_sims=self.max_sims,
        )

        with self._engine_lock:
            self.mcts.wait_ponder(0.5)
            self.mcts.cfg.contempt = contempt
            res = self.mcts.search(
                board,
                simulations=max_sims,
                temperature=0.0,
                time_budget_ms=budget_ms,
                max_time_ms=hard_max_ms,
            )

        if res.best_move is None:
            return

        uci = res.best_move.uci()
        san = res.best_move_san or uci
        cp_stm = res.cp_white if our_color == chess.WHITE else -res.cp_white

        if res.syzygy_hit:
            src = "SYZYGY"
        elif res.mate_found is not None:
            src = f"MATE({res.mate_found})"
        else:
            src = "MCTS"

        flags: list[str] = []
        if res.smart_pruned:
            flags.append("pruned")
        if res.panic_extended:
            flags.append("panic")
        flag_str = f" [{' '.join(flags)}]" if flags else ""

        print(
            f"[Game {game_id}] #{board.fullmove_number} [{src}] {san} ({uci}) | "
            f"sims={res.simulations} (reused={res.reused_visits}) | nps={int(res.nps)} | "
            f"time={res.elapsed_ms:.0f}/{budget_ms:.0f}ms | cp={cp_stm:+d} | "
            f"clock={our_clock_s:.1f}s{flag_str}",
            flush=True,
        )
        ok = self._make_move(game_id, uci)

        if ok and self.ponder and not board.is_game_over() and rem_ms > 8000:
            try:
                self.mcts.ponder_background(board, res.best_move, simulations=400)
            except Exception:
                pass

    def _record_result(self, status: str, winner: str | None, our_color: chess.Color) -> tuple[str, str]:
        our_str = "white" if our_color == chess.WHITE else "black"
        if status in {"draw", "stalemate"} or not winner:
            outcome = "DRAW"
            with self._stats_lock:
                self._draws += 1
                self._games_completed += 1
                score = f"{self._wins}W-{self._draws}D-{self._losses}L"
        elif str(winner).lower() == our_str:
            outcome = "WIN"
            with self._stats_lock:
                self._wins += 1
                self._games_completed += 1
                score = f"{self._wins}W-{self._draws}D-{self._losses}L"
        else:
            outcome = "LOSS"
            with self._stats_lock:
                self._losses += 1
                self._games_completed += 1
                score = f"{self._wins}W-{self._draws}D-{self._losses}L"
        return outcome, score

    def _play_game(self, game_id: str) -> None:
        initial_fen = "startpos"
        our_color: chess.Color | None = None
        opp_name = "unknown"
        opp_rating: int | None = None
        greeted = False
        recorded = False
        print(f"[Game {game_id}] Starting game stream...", flush=True)

        with self._engine_lock:
            if self.mcts is not None:
                self.mcts.wait_ponder(0.5)
                self.mcts.clear_tree()

        try:
            stream_timeout = httpx.Timeout(connect=10.0, read=None, write=15.0, pool=15.0)
            with self._client.stream("GET", f"/api/bot/game/stream/{game_id}", timeout=stream_timeout) as resp:
                if resp.status_code >= 400:
                    print(f"[Game {game_id}] Stream failed ({resp.status_code})", flush=True)
                    return
                for raw_line in resp.iter_lines():
                    if self._stop_event.is_set():
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    etype = event.get("type")
                    if etype == "gameFull":
                        initial_fen = str(event.get("initialFen") or "startpos")
                        white_obj = event.get("white") or {}
                        black_obj = event.get("black") or {}
                        white_id = str(white_obj.get("id") or "").lower()
                        black_id = str(black_obj.get("id") or "").lower()
                        if white_id == self.bot_id:
                            our_color = chess.WHITE
                            opp_obj = black_obj
                        elif black_id == self.bot_id:
                            our_color = chess.BLACK
                            opp_obj = white_obj
                        else:
                            print(f"[Game {game_id}] Bot not found in game participants.", flush=True)
                            return

                        opp_name = str(opp_obj.get("name") or opp_obj.get("id") or "opponent")
                        opp_id = str(opp_obj.get("id") or opp_name).lower()
                        with self._pending_lock:
                            self._cooldown[opp_id] = time.monotonic() + 180.0
                        r = opp_obj.get("rating")
                        opp_rating = int(r) if isinstance(r, int) and not isinstance(r, bool) else None
                        color_name = "White" if our_color == chess.WHITE else "Black"
                        contempt = compute_contempt(opp_rating)
                        print(
                            f"[Game {game_id}] Playing as {color_name} vs {opp_name} ({opp_rating or '?'}) "
                            f"| contempt={contempt:+.2f}",
                            flush=True,
                        )
                        if not greeted:
                            self._post_chat(
                                game_id,
                                "GLHF! I am Arl-2 Pro (41.6M Looped Chessformer + Hybrid Rust MCTS v2) by PayTrizz Research (paytrizz.com).",
                            )
                            greeted = True

                        state = event.get("state") or {}
                        self._choose_and_play(game_id, initial_fen, state, our_color, opp_rating)
                        st_status = str(state.get("status") or "started")
                        if st_status != "started":
                            outcome, score = self._record_result(st_status, state.get("winner"), our_color)
                            recorded = True
                            print(
                                f"[Game {game_id}] Finished: {outcome} ({st_status}) vs {opp_name} ({opp_rating or '?'}) | Session={score}",
                                flush=True,
                            )
                            break

                    elif etype == "gameState":
                        if our_color is None:
                            continue
                        status = str(event.get("status") or "started")
                        if status != "started":
                            outcome, score = self._record_result(status, event.get("winner"), our_color)
                            recorded = True
                            print(
                                f"[Game {game_id}] Finished: {outcome} ({status}) vs {opp_name} ({opp_rating or '?'}) | Session={score}",
                                flush=True,
                            )
                            self._post_chat(
                                game_id,
                                "GG! Thanks for playing against Arl-2 Pro (PayTrizz Research).",
                            )
                            break
                        self._choose_and_play(game_id, initial_fen, event, our_color, opp_rating)
        except Exception as exc:
            print(f"[Game {game_id}] Stream exception: {exc}", flush=True)
        finally:
            with self._games_lock:
                self._active_games.discard(game_id)
            with self._engine_lock:
                if self.mcts is not None:
                    self.mcts.wait_ponder(0.5)
                    self.mcts.clear_tree()
            if not recorded:
                print(f"[Game {game_id}] Closed (incomplete).", flush=True)
            else:
                print(f"[Game {game_id}] Closed.", flush=True)

    def _spawn_game(self, game_id: str) -> None:
        with self._games_lock:
            if game_id in self._active_games:
                return
            self._active_games.add(game_id)
        t = threading.Thread(target=self._play_game, args=(game_id,), daemon=True, name=f"lichess-{game_id}")
        t.start()

    def print_account_summary(self) -> dict[str, Any]:
        acct = self.get_account()
        self.bot_username = str(acct.get("username") or "")
        self.bot_id = str(acct.get("id") or self.bot_username).lower()
        title = str(acct.get("title") or "").upper()
        perfs = acct.get("perfs") or {}
        blitz = perfs.get("blitz") or {}
        bullet = perfs.get("bullet") or {}
        rapid = perfs.get("rapid") or {}
        print(
            f"[Arl-2 Bot] Authenticated as: {self.bot_username} (title={title or 'none'}) | "
            f"Blitz={blitz.get('rating', '?')} ({blitz.get('games', 0)}g) | "
            f"Bullet={bullet.get('rating', '?')} ({bullet.get('games', 0)}g) | "
            f"Rapid={rapid.get('rating', '?')} ({rapid.get('games', 0)}g)",
            flush=True,
        )
        return acct

    def run_forever(self) -> None:
        acct = self.print_account_summary()
        title = str(acct.get("title") or "").upper()
        if title != "BOT":
            raise SystemExit(
                f"Account '{self.bot_username}' is not a BOT account! "
                "Upgrade it to a Lichess BOT first."
            )

        self.load_engine()
        print(
            f"[Arl-2 Bot] Live at https://lichess.org/@/{self.bot_username} "
            f"(TV: https://lichess.org/@/{self.bot_username}/tv | "
            f"speeds={','.join(sorted(self.allowed_speeds))}, max_games={self.max_games})",
            flush=True,
        )
        if self.auto_match:
            t_mm = threading.Thread(target=self._auto_match_loop, daemon=True, name="lichess-automatch")
            t_mm.start()

        backoff = 2.0
        stream_timeout = httpx.Timeout(connect=10.0, read=None, write=15.0, pool=15.0)
        while not self._stop_event.is_set():
            try:
                with self._client.stream("GET", "/api/stream/event", timeout=stream_timeout) as resp:
                    if resp.status_code == 401:
                        raise SystemExit("HTTP 401 Unauthorized: check your Lichess API token (needs bot:play scope).")
                    if resp.status_code >= 400:
                        raise RuntimeError(f"Event stream HTTP {resp.status_code}: {resp.text}")
                    backoff = 2.0
                    for raw_line in resp.iter_lines():
                        if self._stop_event.is_set():
                            break
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        etype = event.get("type")
                        if etype == "challenge":
                            ch = event.get("challenge") or {}
                            cid = str(ch.get("id") or "")
                            challenger_obj = ch.get("challenger") or {}
                            challenger_id = str(challenger_obj.get("id") or "").lower()
                            if challenger_id and challenger_id == self.bot_id:
                                continue
                            challenger = str(challenger_obj.get("name") or "unknown")
                            with self._games_lock:
                                n_active = len(self._active_games)
                            accept, reason = should_accept_challenge(
                                ch,
                                allowed_speeds=self.allowed_speeds,
                                accept_bots=self.accept_bots,
                                accept_rated=self.accept_rated,
                                active_games=n_active,
                                max_games=self.max_games,
                                bot_id=self.bot_id,
                            )
                            if accept:
                                print(f"[Event] Accepting challenge {cid} from {challenger} ({ch.get('speed')})!", flush=True)
                                self._client.post(f"/api/challenge/{cid}/accept")
                            else:
                                print(f"[Event] Declining challenge {cid} from {challenger} (reason={reason}).", flush=True)
                                self._client.post(f"/api/challenge/{cid}/decline", data={"reason": reason or "generic"})

                        elif etype == "challengeDeclined":
                            ch = event.get("challenge") or {}
                            cid = str(ch.get("id") or "")
                            dest_obj = ch.get("destUser") or {}
                            dest = str(dest_obj.get("name") or "opponent")
                            dest_id = str(dest_obj.get("id") or dest).lower()
                            d_reason = str(ch.get("declineReason") or ch.get("declineReasonKey") or "declined")
                            reason_low = d_reason.lower()
                            blacklist_tokens = (
                                "bot",
                                "nobot",
                                "casual",
                                "only accepts",
                                "timecontrol",
                                "rated",
                                "not accepting",
                                "too strong",
                                "too weak",
                                "standard",
                            )
                            if dest_id and any(tok in reason_low for tok in blacklist_tokens):
                                self._no_bot_blacklist.add(dest_id)
                                print(f"[Event] challengeDeclined: {cid} by {dest} ({d_reason}; blacklisted for session)", flush=True)
                            else:
                                print(f"[Event] challengeDeclined: {cid} by {dest} ({d_reason})", flush=True)
                            with self._pending_lock:
                                if cid and cid == self._pending_challenge_id:
                                    self._pending_challenge_id = None
                                    self._pending_challenge_done.set()

                        elif etype == "gameStart":
                            g = event.get("game") or {}
                            gid = str(g.get("gameId") or g.get("id") or "")
                            with self._pending_lock:
                                self._pending_challenge_id = None
                                self._pending_challenge_done.set()
                            if gid:
                                print(
                                    f"[Game {gid}] Watch live: https://lichess.org/{gid} | "
                                    f"TV: https://lichess.org/@/{self.bot_username}/tv",
                                    flush=True,
                                )
                                self._spawn_game(gid)

                        elif etype == "gameFinish":
                            g = event.get("game") or {}
                            gid = str(g.get("gameId") or g.get("id") or "")
                            print(f"[Event] gameFinish: {gid}", flush=True)

            except SystemExit:
                raise
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                print(f"[Arl-2 Bot] Event stream error: {exc}. Reconnecting in {backoff:.1f}s...", flush=True)
                time.sleep(backoff)
                backoff = min(30.0, backoff * 1.5)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PayTrizz Research Arl-2 Pro Lichess Bot (Hybrid Rust MCTS v2.2)")
    p.add_argument("--token", type=str, default=None, help="Lichess OAuth token (bot:play).")
    p.add_argument("--upgrade-to-bot", action="store_true", help="Upgrade a fresh 0-game account to a permanent Lichess BOT and exit.")
    p.add_argument("--check-only", action="store_true", help="Verify authentication and print account ratings, then exit.")
    p.add_argument("--checkpoint", type=str, default=_default_checkpoint())
    p.add_argument("--opening-book", type=str, default=_default_opening_book())
    p.add_argument("--no-opening-book", action="store_true", help="Disable Polyglot opening book.")
    p.add_argument("--book-max-ply", type=int, default=16)
    p.add_argument("--syzygy-dir", type=str, default=_default_syzygy_dir())
    p.add_argument("--online-tb", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ponder", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-sims", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cpuct", type=float, default=1.75)
    p.add_argument("--policy-temp", type=float, default=1.35)
    p.add_argument("--uncertainty-beta", type=float, default=2.0)
    p.add_argument("--mlh-weight", type=float, default=0.015)
    p.add_argument("--mate-solver-nodes", type=int, default=4000)
    p.add_argument("--root-loops", type=int, default=4)
    p.add_argument("--leaf-loops", type=int, default=2)
    p.add_argument("--use-cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--move-overhead-ms", type=int, default=450)
    p.add_argument("--max-move-time-ms", type=int, default=4500)
    p.add_argument("--speeds", type=str, default="bullet,blitz,rapid,classical")
    p.add_argument("--accept-bots", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--accept-rated", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-games", type=int, default=1)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--challenge", type=str, default=None, help="Send a challenge to a username/bot before entering event loop.")
    p.add_argument("--auto-match", action="store_true", help="Automatically find and challenge online Lichess BOTs.")
    p.add_argument("--target-min-elo", type=int, default=2300)
    p.add_argument("--target-max-elo", type=int, default=2950)
    p.add_argument("--match-speed", choices=["bullet", "blitz", "rapid", "classical"], default="blitz")
    p.add_argument("--match-interval", type=int, default=6)
    p.add_argument("--match-limit", type=int, default=0)
    p.add_argument("--clock-limit", type=int, default=None)
    p.add_argument("--clock-increment", type=int, default=None)
    p.add_argument("--rated", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    token = load_token(args.token)
    speeds = {s.strip().lower() for s in args.speeds.split(",") if s.strip()}
    def_lim, def_inc = _default_clock_for_speed(args.match_speed)
    clock_limit = def_lim if args.clock_limit is None else args.clock_limit
    clock_inc = def_inc if args.clock_increment is None else args.clock_increment
    book_path = None if args.no_opening_book else args.opening_book

    runner = LichessBotV2Runner(
        token=token,
        checkpoint_path=args.checkpoint,
        opening_book_path=book_path,
        book_max_ply=args.book_max_ply,
        syzygy_dir=args.syzygy_dir,
        online_tb=args.online_tb,
        ponder=args.ponder,
        max_sims=args.max_sims,
        batch_size=args.batch_size,
        cpuct=args.cpuct,
        policy_temp=args.policy_temp,
        uncertainty_beta=args.uncertainty_beta,
        mlh_weight=args.mlh_weight,
        mate_solver_nodes=args.mate_solver_nodes,
        root_loops=args.root_loops,
        leaf_loops=args.leaf_loops,
        use_cuda_graph=args.use_cuda_graph,
        move_overhead_ms=args.move_overhead_ms,
        max_move_time_ms=args.max_move_time_ms,
        allowed_speeds=speeds,
        accept_bots=args.accept_bots,
        accept_rated=args.accept_rated,
        max_games=args.max_games,
        device=args.device,
        auto_match=args.auto_match,
        target_min_elo=args.target_min_elo,
        target_max_elo=args.target_max_elo,
        match_speed=args.match_speed,
        match_interval=args.match_interval,
        match_limit=args.match_limit,
        match_clock_limit=clock_limit,
        match_clock_increment=clock_inc,
        match_rated=args.rated,
    )

    def _handle_sigint(_sig: int, _frame: Any) -> None:
        print("\n[Arl-2 Bot] Shutting down gracefully...", flush=True)
        runner.close()

    signal.signal(signal.SIGINT, _handle_sigint)

    try:
        if args.upgrade_to_bot:
            acct = runner.print_account_summary()
            uname = str(acct.get("username") or "?")
            if str(acct.get("title") or "").upper() == "BOT":
                print(f"[Arl-2 Bot] '{uname}' is already a BOT account!", flush=True)
                return
            print(f"[Arl-2 Bot] Upgrading '{uname}' to a permanent Lichess BOT account...", flush=True)
            runner.upgrade_to_bot()
            print(
                f"[Arl-2 Bot] Success! '{uname}' now has the purple BOT badge!\n"
                f"Check live at: https://lichess.org/@/{uname}",
                flush=True,
            )
            return

        if args.check_only:
            acct = runner.print_account_summary()
            title = str(acct.get("title") or "").upper()
            if title != "BOT":
                raise SystemExit(f"Account '{runner.bot_username}' is not a BOT account!")
            return

        if args.challenge:
            runner.load_engine()
            print(
                f"[Arl-2 Bot] Sending {'rated' if args.rated else 'casual'} {clock_limit}+{clock_inc} "
                f"challenge to '{args.challenge}'...",
                flush=True,
            )
            ch = runner.send_challenge(
                args.challenge,
                clock_limit=clock_limit,
                clock_increment=clock_inc,
                rated=args.rated,
            )
            print(f"[Arl-2 Bot] Challenge created: {ch.get('url') or ch.get('id')}", flush=True)

        runner.run_forever()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
