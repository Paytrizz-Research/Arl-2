"""Smoke tests for Arl-2 Pro Lichess Control Panel API."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot_panel.app import app  # noqa: E402


def main() -> None:
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200, f"GET / failed: {r_home.status_code}"
    assert "Arl-2 Pro Lichess Panel" in r_home.text
    assert "no-store" in r_home.headers.get("cache-control", "")
    print("[PASS] GET / (HTML ok, Cache-Control no-store)")

    r_opts = client.get("/api/options")
    assert r_opts.status_code == 200
    opts = r_opts.json()
    assert len(opts["checkpoints"]) >= 1
    assert opts["opening_book_available"] is True
    assert opts["syzygy_available"] is True
    print(f"[PASS] GET /api/options (ckpts={len(opts['checkpoints'])}, book={opts['opening_book_size_mb']}MB, syz={opts['syzygy_count']})")

    r_acct = client.get("/api/account")
    assert r_acct.status_code == 200
    acct = r_acct.json()
    assert "token" not in {k.lower() for k in acct.keys()}
    assert "lip_" not in r_acct.text
    print(f"[PASS] GET /api/account (has_token={acct['has_token']}, user={acct['username']}, is_bot={acct['is_bot']})")

    r_status = client.get("/api/status?since=0")
    assert r_status.status_code == 200
    st = r_status.json()
    assert st["running"] is False
    print("[PASS] GET /api/status (running=False)")

    # Validation check: min_elo > max_elo must return 400
    r_bad = client.post(
        "/api/start",
        json={
            "checkpoint": opts["default_checkpoint"],
            "match_speed": "blitz",
            "target_min_elo": 3000,
            "target_max_elo": 2000,
        },
    )
    assert r_bad.status_code == 400
    print("[PASS] POST /api/start validation (min_elo > max_elo -> 400)")

    # Validation check: invalid speed must return 400
    r_bad2 = client.post(
        "/api/start",
        json={
            "checkpoint": opts["default_checkpoint"],
            "match_speed": "hyperbullet",
        },
    )
    assert r_bad2.status_code == 400
    print("[PASS] POST /api/start validation (invalid speed -> 400)")

    # Validation check: checkpoint traversal outside chess-2 must return 400
    r_bad3 = client.post(
        "/api/start",
        json={
            "checkpoint": "../Chess/scripts/lichess_bot.py",
            "match_speed": "blitz",
        },
    )
    assert r_bad3.status_code == 400
    print("[PASS] POST /api/start validation (path traversal -> 400)")

    print("ALL BOT PANEL TESTS PASSED!")


if __name__ == "__main__":
    main()
