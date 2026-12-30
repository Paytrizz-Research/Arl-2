"""Localhost Web Control Panel for Arl-2 Pro Lichess Bot (PayTrizz Research).

Run with:
    start_bot_panel.ps1
or:
    uvicorn bot_panel.app:app --host 127.0.0.1 --port 8020
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
BOT_SCRIPT = ROOT / "scripts" / "lichess_bot_v2.py"
PYTHON_EXE = Path(os.environ.get("ARL2_PYTHON") or sys.executable)

TOKEN_PRIMARY = ROOT / ".lichess_token"
LICHESS_API = "https://lichess.org"

VALID_SPEEDS = ("bullet", "blitz", "rapid", "classical")
VALID_COLORS = ("random", "white", "black")

RE_WATCH = re.compile(r"\[Game\s+([A-Za-z0-9]+)\]\s+Watch live:\s+(https://lichess\.org/[A-Za-z0-9]+)")
RE_PLAYING = re.compile(r"\[Game\s+([A-Za-z0-9]+)\]\s+Playing as\s+(White|Black)\s+vs\s+(.+?)(?:\s*\|\s*contempt=.*)?$")
RE_FINISHED = re.compile(r"\[Game\s+([A-Za-z0-9]+)\]\s+Finished:\s+(WIN|DRAW|LOSS)\b")
RE_CLOSED = re.compile(r"\[Game\s+([A-Za-z0-9]+)\]\s+Closed")
RE_MOVE = re.compile(r"\[Game\s+([A-Za-z0-9]+)\]\s+#\d+\s+\[(BOOK|MCTS|SYZYGY|TB7|MATE(?:\([^)]*\))?|FORCED)\]")


def _read_token() -> tuple[str | None, str]:
    """Return (token_or_none, source_label). Never log or expose the token value."""
    if TOKEN_PRIMARY.exists():
        tok = TOKEN_PRIMARY.read_text(encoding="utf-8-sig").lstrip("\ufeff").strip()
        if tok:
            return tok, "chess-2"
    for env_name in ("LICHESS_TOKEN", "LICHESS_BOT_TOKEN"):
        env_tok = os.environ.get(env_name, "").strip()
        if env_tok:
            return env_tok, f"env:{env_name}"
    return None, "none"


def _fetch_account_summary() -> dict[str, Any]:
    token, source = _read_token()
    base: dict[str, Any] = {
        "has_token": bool(token),
        "token_source": source,
        "username": None,
        "title": None,
        "is_bot": False,
        "perfs": {},
        "profile_url": None,
        "tv_url": None,
        "error": None,
    }
    if not token:
        base["error"] = "Belum ada token Lichess. Simpan token lip_... di panel ini."
        return base

    try:
        with httpx.Client(
            base_url=LICHESS_API,
            headers={"Authorization": f"Bearer {token}"},
            timeout=10.0,
        ) as client:
            resp = client.get("/api/account")
        if resp.status_code == 401:
            base["error"] = "Token ditolak Lichess (HTTP 401). Cek ulang token lip_... kamu."
            return base
        if resp.status_code >= 400:
            base["error"] = f"Lichess mengembalikan HTTP {resp.status_code}."
            return base
        acct = resp.json()
        username = str(acct.get("username") or "")
        title = str(acct.get("title") or "").upper() or None
        raw_perfs = acct.get("perfs") or {}
        perfs: dict[str, dict[str, Any]] = {}
        for sp in VALID_SPEEDS:
            p = raw_perfs.get(sp) or {}
            perfs[sp] = {
                "rating": p.get("rating"),
                "games": int(p.get("games") or 0),
                "prov": bool(p.get("prov", False)),
            }
        base.update(
            {
                "username": username,
                "title": title,
                "is_bot": title == "BOT",
                "perfs": perfs,
                "profile_url": f"https://lichess.org/@/{username}" if username else None,
                "tv_url": f"https://lichess.org/@/{username}/tv" if username else None,
            }
        )
        return base
    except Exception as exc:
        base["error"] = f"Gagal menghubungi Lichess: {exc}"
        return base


def _classify_log_level(line: str) -> str:
    low = line.lower()
    if any(k in low for k in ("error", "exception", "traceback", "failed", "http 401", "http 429", "rejected")):
        return "error"
    if "[book]" in low:
        return "book"
    if "[syzygy]" in low or "[tb7]" in low:
        return "tb"
    if "[mate" in low:
        return "mate"
    if "[mcts]" in low or "[forced]" in low:
        return "move"
    if "[automatch]" in low:
        return "match"
    if "[game " in low:
        return "game"
    if "[event]" in low:
        return "event"
    return "info"


class StartBotPayload(BaseModel):
    checkpoint: str = Field(default="checkpoints/arl2_pro_v21_anneal/best.pt")
    opening_book: bool = True
    book_max_ply: int = Field(default=16, ge=0, le=40)
    online_tb: bool = True
    use_cuda_graph: bool = True
    ponder: bool = False
    root_loops: int = Field(default=4, ge=1, le=8)
    leaf_loops: int = Field(default=2, ge=1, le=6)
    max_sims: int = Field(default=12000, ge=64, le=100000)
    max_move_time_ms: int = Field(default=4500, ge=250, le=30000)
    move_overhead_ms: int = Field(default=450, ge=100, le=5000)
    auto_match: bool = True
    match_speed: str = "blitz"
    clock_limit: int = Field(default=180, ge=15, le=10800)
    clock_increment: int = Field(default=2, ge=0, le=180)
    rated: bool = True
    target_min_elo: int = Field(default=2200, ge=600, le=3600)
    target_max_elo: int = Field(default=2950, ge=600, le=3800)
    match_interval: int = Field(default=6, ge=3, le=120)
    match_limit: int = Field(default=0, ge=0, le=500)
    accept_bots: bool = True
    accept_rated: bool = True
    allowed_speeds: list[str] = Field(default_factory=lambda: list(VALID_SPEEDS))


class TokenPayload(BaseModel):
    token: str = Field(min_length=8, max_length=256)


class ChallengePayload(BaseModel):
    username: str = Field(min_length=2, max_length=60)
    clock_limit: int = Field(default=180, ge=15, le=10800)
    clock_increment: int = Field(default=2, ge=0, le=180)
    rated: bool = True
    color: str = "random"


class BotProcessManager:
    """Manages a single lichess_bot_v2.py subprocess and streams parsed logs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._started_at: float | None = None
        self._config: dict[str, Any] | None = None
        self._logs: deque[dict[str, Any]] = deque(maxlen=600)
        self._seq = 0
        self._stats: dict[str, Any] = self._empty_stats()

    @staticmethod
    def _empty_stats() -> dict[str, Any]:
        return {
            "active_game_id": None,
            "active_game_url": None,
            "active_opponent": None,
            "active_color": None,
            "last_move": None,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "games_completed": 0,
        }

    def _append_log(self, text: str, level: str | None = None) -> None:
        clean = text.rstrip("\r\n")
        if not clean:
            return
        with self._lock:
            self._seq += 1
            self._logs.append(
                {
                    "seq": self._seq,
                    "text": clean,
                    "level": level or _classify_log_level(clean),
                }
            )
            self._update_stats_locked(clean)

    def _update_stats_locked(self, line: str) -> None:
        m = RE_WATCH.search(line)
        if m:
            self._stats["active_game_id"] = m.group(1)
            self._stats["active_game_url"] = m.group(2)
            self._stats["active_opponent"] = None
            self._stats["active_color"] = None
            return

        m = RE_PLAYING.search(line)
        if m:
            self._stats["active_game_id"] = m.group(1)
            self._stats["active_game_url"] = f"https://lichess.org/{m.group(1)}"
            self._stats["active_color"] = m.group(2)
            self._stats["active_opponent"] = m.group(3).strip()
            return

        if RE_MOVE.search(line):
            self._stats["last_move"] = line
            return

        m = RE_FINISHED.search(line)
        if m:
            outcome = m.group(2)
            if outcome == "WIN":
                self._stats["wins"] += 1
            elif outcome == "DRAW":
                self._stats["draws"] += 1
            elif outcome == "LOSS":
                self._stats["losses"] += 1
            self._stats["games_completed"] += 1
            return

        m = RE_CLOSED.search(line)
        if m and self._stats.get("active_game_id") == m.group(1):
            self._stats["active_game_id"] = None
            self._stats["active_game_url"] = None
            self._stats["active_opponent"] = None
            self._stats["active_color"] = None

    def _is_running_locked(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _read_loop(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stdout is not None
            for raw_line in iter(proc.stdout.readline, ""):
                if not raw_line:
                    break
                self._append_log(raw_line)
        except Exception as exc:
            self._append_log(f"[Panel] Reader error: {exc}", level="error")
        finally:
            rc = proc.poll()
            self._append_log(f"[Panel] Proses bot berhenti (exit code={rc}).", level="info")
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._started_at = None
                    self._stats["active_game_id"] = None
                    self._stats["active_game_url"] = None
                    self._stats["active_opponent"] = None
                    self._stats["active_color"] = None

    def _resolve_checkpoint(self, raw_ckpt: str) -> Path:
        root_resolved = ROOT.resolve()
        candidate = Path(raw_ckpt)
        if not candidate.is_absolute():
            candidate = (ROOT / candidate).resolve()
        else:
            candidate = candidate.resolve()
        try:
            candidate.relative_to(root_resolved)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Checkpoint harus berada di dalam folder chess-2.") from exc
        if not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=400, detail=f"Checkpoint tidak ditemukan: {raw_ckpt}")
        return candidate

    def start(self, payload: StartBotPayload) -> dict[str, Any]:
        token, _ = _read_token()
        if not token:
            raise HTTPException(status_code=400, detail="Belum ada token Lichess. Simpan token lip_... terlebih dahulu.")

        speed = payload.match_speed.lower().strip()
        if speed not in VALID_SPEEDS:
            raise HTTPException(status_code=400, detail=f"Speed tidak valid: {speed}")

        if payload.target_min_elo > payload.target_max_elo:
            raise HTTPException(status_code=400, detail="Elo minimum tidak boleh lebih besar dari Elo maksimum.")

        allowed = [s.lower().strip() for s in payload.allowed_speeds if s.lower().strip() in VALID_SPEEDS]
        if not allowed:
            raise HTTPException(status_code=400, detail="Minimal pilih 1 kecepatan game untuk challenge masuk.")

        ckpt_path = self._resolve_checkpoint(payload.checkpoint)

        cmd = [
            str(PYTHON_EXE),
            "-u",
            str(BOT_SCRIPT),
            "--checkpoint",
            str(ckpt_path),
            "--book-max-ply",
            str(payload.book_max_ply),
            "--root-loops",
            str(payload.root_loops),
            "--leaf-loops",
            str(payload.leaf_loops),
            "--max-sims",
            str(payload.max_sims),
            "--max-move-time-ms",
            str(payload.max_move_time_ms),
            "--move-overhead-ms",
            str(payload.move_overhead_ms),
            "--match-speed",
            speed,
            "--clock-limit",
            str(payload.clock_limit),
            "--clock-increment",
            str(payload.clock_increment),
            "--target-min-elo",
            str(payload.target_min_elo),
            "--target-max-elo",
            str(payload.target_max_elo),
            "--match-interval",
            str(payload.match_interval),
            "--match-limit",
            str(payload.match_limit),
            "--speeds",
            ",".join(allowed),
        ]
        if not payload.opening_book:
            cmd.append("--no-opening-book")
        cmd.append("--online-tb" if payload.online_tb else "--no-online-tb")
        cmd.append("--use-cuda-graph" if payload.use_cuda_graph else "--no-use-cuda-graph")
        cmd.append("--ponder" if payload.ponder else "--no-ponder")
        cmd.append("--rated" if payload.rated else "--no-rated")
        cmd.append("--accept-bots" if payload.accept_bots else "--no-accept-bots")
        cmd.append("--accept-rated" if payload.accept_rated else "--no-accept-rated")
        if payload.auto_match:
            cmd.append("--auto-match")

        with self._lock:
            if self._is_running_locked():
                raise HTTPException(status_code=409, detail="Bot masih berjalan. Klik Stop Bot dulu sebelum mulai ulang.")
            self._stats = self._empty_stats()
            self._config = payload.model_dump()
            self._config["match_speed"] = speed
            self._config["allowed_speeds"] = allowed
            self._config["checkpoint"] = str(ckpt_path.relative_to(ROOT)).replace("\\", "/")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    creationflags=creationflags,
                )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Gagal menjalankan bot: {exc}") from exc

            self._proc = proc
            self._started_at = time.monotonic()
            self._reader_thread = threading.Thread(target=self._read_loop, args=(proc,), daemon=True, name="bot-log-reader")
            self._reader_thread.start()

        preview = " ".join(cmd[2:])
        self._append_log(f"[Panel] Bot dimulai (PID={proc.pid}).", level="info")
        return {
            "ok": True,
            "pid": proc.pid,
            "cmd_preview": preview,
            "status": self.status(since=0),
        }

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return {"ok": True, "already_stopped": True, "status": self.status(since=0)}

        self._append_log("[Panel] Menghentikan proses bot...", level="info")
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        except Exception:
            pass

        with self._lock:
            if self._proc is proc:
                self._proc = None
                self._started_at = None
                self._stats["active_game_id"] = None
                self._stats["active_game_url"] = None
                self._stats["active_opponent"] = None
                self._stats["active_color"] = None

        return {"ok": True, "already_stopped": False, "status": self.status(since=0)}

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()

    def status(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            running = self._is_running_locked()
            pid = self._proc.pid if running and self._proc is not None else None
            uptime = round(time.monotonic() - self._started_at, 1) if running and self._started_at is not None else 0.0
            new_logs = [entry for entry in self._logs if entry["seq"] > since]
            return {
                "running": running,
                "pid": pid,
                "uptime_sec": uptime,
                "config": self._config,
                "stats": dict(self._stats),
                "logs": new_logs,
                "last_seq": self._seq,
            }


manager = BotProcessManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    manager.stop()


app = FastAPI(title="Arl-2 Pro Lichess Control Panel", lifespan=lifespan)


@app.middleware("http")
async def add_no_store_header(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/options")
def get_options() -> dict[str, Any]:
    ckpts: list[dict[str, Any]] = []
    ckpt_root = ROOT / "checkpoints"
    if ckpt_root.exists():
        for pattern in ("*/best.pt", "*/latest.pt"):
            for p in sorted(ckpt_root.glob(pattern)):
                rel = str(p.relative_to(ROOT)).replace("\\", "/")
                size_mb = round(p.stat().st_size / (1024 * 1024), 1)
                ckpts.append({"path": rel, "label": f"{p.parent.name}/{p.name} ({size_mb} MB)", "size_mb": size_mb})
    ckpts.sort(key=lambda item: (0 if "v21_anneal/best.pt" in item["path"] else 1, 0 if item["path"].endswith("best.pt") else 1, item["path"]))

    book_path = ROOT / "tools" / "books" / "opening.bin"
    book_exists = book_path.exists()
    book_size_mb = round(book_path.stat().st_size / (1024 * 1024), 2) if book_exists else 0.0

    syz_dir = ROOT / "tools" / "syzygy"
    syz_count = len(list(syz_dir.glob("*.rtbw"))) if syz_dir.exists() else 0

    return {
        "checkpoints": ckpts,
        "default_checkpoint": ckpts[0]["path"] if ckpts else "checkpoints/arl2_pro_v21_anneal/best.pt",
        "opening_book_available": book_exists,
        "opening_book_size_mb": book_size_mb,
        "syzygy_available": syz_count > 0,
        "syzygy_count": syz_count,
        "python_exe": str(PYTHON_EXE),
    }


@app.get("/api/account")
def get_account() -> dict[str, Any]:
    return _fetch_account_summary()


@app.post("/api/token")
def save_token(payload: TokenPayload) -> dict[str, Any]:
    cleaned = payload.token.strip()
    if len(cleaned) < 8 or any(ch.isspace() for ch in cleaned):
        raise HTTPException(status_code=400, detail="Format token tidak valid. Paste token lip_... tanpa spasi.")

    tmp_path = TOKEN_PRIMARY.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        f.write(cleaned)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, TOKEN_PRIMARY)

    summary = _fetch_account_summary()
    return {"ok": summary.get("error") is None, "account": summary}


@app.post("/api/upgrade-bot")
def upgrade_bot() -> dict[str, Any]:
    token, _ = _read_token()
    if not token:
        raise HTTPException(status_code=400, detail="Belum ada token Lichess. Simpan token terlebih dahulu.")
    current = _fetch_account_summary()
    if current.get("error"):
        raise HTTPException(status_code=400, detail=current["error"])
    if current.get("is_bot"):
        return {"ok": True, "already_bot": True, "account": current}

    try:
        with httpx.Client(
            base_url=LICHESS_API,
            headers={"Authorization": f"Bearer {token}"},
            timeout=15.0,
        ) as client:
            resp = client.post("/api/bot/account/upgrade")
        if resp.status_code >= 400:
            detail = resp.text.strip() or f"HTTP {resp.status_code}"
            raise HTTPException(status_code=resp.status_code, detail=f"Gagal upgrade ke BOT: {detail}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menghubungi Lichess: {exc}") from exc

    updated = _fetch_account_summary()
    return {"ok": True, "already_bot": False, "account": updated}


@app.get("/api/status")
def get_status(since: int = 0) -> dict[str, Any]:
    return manager.status(since=since)


@app.post("/api/start")
def start_bot(payload: StartBotPayload) -> dict[str, Any]:
    return manager.start(payload)


@app.post("/api/stop")
def stop_bot() -> dict[str, Any]:
    return manager.stop()


@app.post("/api/logs/clear")
def clear_logs() -> JSONResponse:
    manager.clear_logs()
    return JSONResponse({"ok": True})


@app.post("/api/challenge")
def send_manual_challenge(payload: ChallengePayload) -> dict[str, Any]:
    token, _ = _read_token()
    if not token:
        raise HTTPException(status_code=400, detail="Belum ada token Lichess. Simpan token terlebih dahulu.")
    username = payload.username.strip()
    if not username or any(ch.isspace() for ch in username):
        raise HTTPException(status_code=400, detail="Username lawan tidak valid.")
    color = payload.color.lower().strip()
    if color not in VALID_COLORS:
        raise HTTPException(status_code=400, detail="Warna tidak valid.")

    data = {
        "rated": "true" if payload.rated else "false",
        "clock.limit": str(int(payload.clock_limit)),
        "clock.increment": str(int(payload.clock_increment)),
        "color": color,
        "variant": "standard",
    }
    try:
        with httpx.Client(
            base_url=LICHESS_API,
            headers={"Authorization": f"Bearer {token}"},
            timeout=15.0,
        ) as client:
            resp = client.post(f"/api/challenge/{username}", data=data)
        if resp.status_code == 429:
            raise HTTPException(status_code=429, detail="Rate limited oleh Lichess (HTTP 429). Tunggu sebentar.")
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=f"Gagal mengirim tantangan: {resp.text.strip()}")
        ch = resp.json()
        cid = str(ch.get("id") or "")
        url = str(ch.get("url") or (f"https://lichess.org/{cid}" if cid else ""))
        return {"ok": True, "id": cid, "url": url}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menghubungi Lichess: {exc}") from exc
