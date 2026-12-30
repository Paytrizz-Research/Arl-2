"""Parallel atomic downloader for Syzygy 3-4-5 piece endgame tablebases from Lichess mirror.

Total size: ~940 MB (145 WDL + 145 DTZ files).
Saves to: tools/syzygy/
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import chess
import chess.syzygy
import httpx

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "tools" / "syzygy"
MIRRORS = [
    ("https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/", ".rtbw"),
    ("https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/", ".rtbz"),
]
_HREF_RE = re.compile(r'href="([^"]+)"')


def list_files(url: str, ext: str) -> list[tuple[str, str]]:
    r = httpx.get(url, timeout=30.0, follow_redirects=True)
    r.raise_for_status()
    names = sorted(set(m.group(1) for m in _HREF_RE.finditer(r.text) if m.group(1).endswith(ext)))
    return [(name, url + name) for name in names]


def download_one(name: str, url: str) -> tuple[str, int, bool]:
    dst = OUT_DIR / name
    if dst.exists() and dst.stat().st_size > 0:
        return name, dst.stat().st_size, False
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if tmp.exists() and tmp.stat().st_size > 0:
        try:
            hr = httpx.head(url, timeout=30.0, follow_redirects=True)
            cl = int(hr.headers.get("content-length", "0"))
            if cl > 0 and tmp.stat().st_size == cl:
                os.replace(tmp, dst)
                return name, cl, False
        except Exception:
            pass
    with httpx.stream("GET", url, timeout=120.0, follow_redirects=True) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=1 << 16):
                f.write(chunk)
            f.flush()
    os.replace(tmp, dst)
    return name, dst.stat().st_size, True


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, str]] = []
    for url, ext in MIRRORS:
        items = list_files(url, ext)
        print(f"[Syzygy] Listed {len(items)} {ext} files from {url}", flush=True)
        tasks.extend(items)

    total_bytes = 0
    downloaded = 0
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_one, name, url) for name, url in tasks]
        for fut in as_completed(futs):
            name, sz, is_new = fut.result()
            total_bytes += sz
            done += 1
            if is_new:
                downloaded += 1
            if done % 50 == 0 or done == len(tasks):
                print(
                    f"[Syzygy] Progress {done}/{len(tasks)} ({downloaded} new) | {total_bytes/1e6:.1f} MB",
                    flush=True,
                )

    # Verify tablebase probe on K+P vs K endgame
    with chess.syzygy.open_tablebase(str(OUT_DIR)) as tb:
        b = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
        wdl = tb.probe_wdl(b)
        dtz = tb.probe_dtz(b)
        print(f"[Syzygy] Probe K+P vs K -> WDL={wdl}, DTZ={dtz} (expected WDL=2 win)", flush=True)
        assert wdl == 2, f"Unexpected WDL={wdl}"
    print(f"[Syzygy] COMPLETE! {len(tasks)} files, {total_bytes/1e6:.1f} MB in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
