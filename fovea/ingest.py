"""Ingest any video into the fovea corpus.

    uv run python -m fovea ingest /path/to/video.mp4 --id myvid --title "My Video"
    uv run python -m fovea ingest https://example.com/video.mp4

Costs: retina indexing at 4.2¢/min (printed before the metered step) + asset
storage. Local file is kept/copied into media/ so the UI's eye panel can play
the clips the agent pays to watch.
"""

import pathlib
import re
import shutil
import subprocess
import sys

from .config import cfg
from .memo import get_memo
from .perception import RealPerception
from .seed import MEDIA, set_env_var


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:24] or "video"


def ingest(source: str, video_id: str | None = None, title: str | None = None,
           yes: bool = False) -> int:
    p = RealPerception()
    MEDIA.mkdir(exist_ok=True)

    # 1. materialize the file locally (the eye panel needs it; uploads need it)
    if source.startswith(("http://", "https://")):
        name = pathlib.Path(source.split("?")[0]).name or "video.mp4"
        local = MEDIA / name
        if not local.exists():
            print(f"downloading {source} ...", flush=True)
            r = subprocess.run(["curl", "-L", "--fail", "-o", str(local), source])
            if r.returncode != 0:
                print("download failed"); return 1
    else:
        src = pathlib.Path(source).expanduser().resolve()
        if not src.exists():
            print(f"no such file: {src}"); return 1
        local = MEDIA / src.name
        if local.resolve() != src:
            shutil.copy2(src, local)
    size_mb = local.stat().st_size / 1e6
    print(f"media: {local.name} ({size_mb:.0f} MB)")
    if size_mb > 2000:
        print("warning: >2GB exceeds Pegasus 1.5's input limit — saccades may fail")

    # Preflight with ffprobe (if present) BEFORE spending: Marengo rejects
    # <360x360 and >5184x2160 (learned the hard way: 426x240 → 400).
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", str(local)],
            capture_output=True, text=True, timeout=30)
        w, h = (int(x) for x in out.stdout.strip().split(",")[:2])
        print(f"resolution: {w}x{h}")
        if w < 360 or h < 360:
            print(f"ABORT: {w}x{h} is below TwelveLabs' 360x360 minimum — "
                  "pick a higher-resolution source.")
            return 1
        if w > 5184 or h > 2160:
            print(f"ABORT: {w}x{h} exceeds the 5184x2160 maximum.")
            return 1
    except FileNotFoundError:
        print("(ffprobe not found — skipping resolution preflight)")
    except Exception as e:
        print(f"(resolution preflight skipped: {e})")

    video_id = video_id or slugify(local.stem)
    title = title or local.stem

    # 2. retina index (created on first ever ingest)
    index_id = cfg.retina_index_id
    if not index_id:
        index_id = p.create_retina_index("fovea-retina")
        set_env_var("FOVEA_RETINA_INDEX_ID", index_id)
        print(f"created retina index {index_id} (set FOVEA_RETINA_INDEX_ID)")

    # 3. the two uploads (asset for saccades; retina for search)
    print("uploading asset (for clip saccades) ...", flush=True)
    asset_id = p.upload_asset(str(local))
    print(f"asset: {asset_id}")

    print("indexing into retina (Marengo, 4.2¢/min — the one metered step; "
          "polls until ready) ...", flush=True)
    r = p.ingest(index_id, video_file=str(local))
    tl_video_id = r["tl_video_id"]

    # 4. register in the memo graph
    meta = p.video_meta(index_id, tl_video_id)
    duration = meta["duration_s"]
    retina_cents = cfg.prices.index_cents(duration)
    get_memo().upsert_video(
        video_id, title, duration,
        tl_video_id=tl_video_id, asset_id=asset_id,
        source_url=source if source.startswith("http") else None,
        retina_cost_cents=retina_cents, media_file=local.name,
    )
    print(f"\nready: {video_id} — \"{title}\" · {duration:.0f}s · retina {retina_cents:.1f}¢")
    print("ask away:  uv run python -m fovea serve   →  http://localhost:8465")
    return 0


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="fovea ingest")
    ap.add_argument("source", help="local file path or direct http(s) URL")
    ap.add_argument("--id", dest="video_id", default=None)
    ap.add_argument("--title", default=None)
    args = ap.parse_args(argv)
    return ingest(args.source, args.video_id, args.title)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
