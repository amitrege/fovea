"""Seed the corpus: download Big Buck Bunny, build the retina, upload the asset.

    uv run python -m fovea.seed

Idempotent — state cached in .seed.json, safe to re-run after any failure.
Costs: retina indexing ≈ duration_min × 4.2¢ (≈42¢ for the 10-min seed video).
"""

import json
import pathlib
import subprocess
import sys

from .config import cfg
from .memo import get_memo
from .perception import RealPerception

ROOT = pathlib.Path(__file__).resolve().parent.parent
MEDIA = ROOT / "media"
STATE = ROOT / ".seed.json"

BBB_MIRRORS = [
    "https://archive.org/download/BigBuckBunny_124/Content/big_buck_bunny_720p_surround.mp4",
    "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4",
]
BBB_URL = BBB_MIRRORS[0]
BBB_FILE = MEDIA / "BigBuckBunny.mp4"
INDEX_NAME = "fovea-retina"
VIDEO_ID = "bbb"


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=2))


def set_env_var(name: str, value: str) -> None:
    env = ROOT / ".env"
    lines = env.read_text().splitlines() if env.exists() else []
    for i, ln in enumerate(lines):
        if ln.split("=", 1)[0].strip() == name:
            lines[i] = f"{name}={value}"
            break
    else:
        lines.append(f"{name}={value}")
    env.write_text("\n".join(lines) + "\n")


def main() -> int:
    st = load_state()
    p = RealPerception()
    MEDIA.mkdir(exist_ok=True)

    # 1. download
    if not BBB_FILE.exists() or BBB_FILE.stat().st_size < 10_000_000:
        for url in BBB_MIRRORS:
            print(f"downloading {url} ...", flush=True)
            r = subprocess.run(["curl", "-L", "--fail", "-o", str(BBB_FILE), url])
            if r.returncode == 0 and BBB_FILE.stat().st_size > 10_000_000:
                break
        else:
            print("all mirrors failed"); return 1
    print(f"media: {BBB_FILE.name} ({BBB_FILE.stat().st_size/1e6:.0f} MB)", flush=True)

    # 2. retina index (Marengo only — the cheap peripheral pass)
    if not st.get("index_id"):
        st["index_id"] = p.create_retina_index(INDEX_NAME)
        save_state(st)
        set_env_var("FOVEA_RETINA_INDEX_ID", st["index_id"])
    print(f"retina index: {st['index_id']}", flush=True)

    # 3. asset upload (stable target for Pegasus 1.5 clip saccades)
    if not st.get("asset_id"):
        print("uploading asset ...", flush=True)
        st["asset_id"] = p.upload_asset(str(BBB_FILE))
        save_state(st)
    print(f"asset: {st['asset_id']}", flush=True)

    # 4. ingest into retina (the metered step: ≈42¢ for ~10 min)
    if not st.get("tl_video_id"):
        print("ingesting into retina index (polls until ready; ~5-15 min) ...", flush=True)
        r = p.ingest(st["index_id"], video_file=str(BBB_FILE))
        st["tl_video_id"] = r["tl_video_id"]
        save_state(st)
    print(f"tl_video_id: {st['tl_video_id']}", flush=True)

    # 5. metadata + memo graph node
    meta = p.video_meta(st["index_id"], st["tl_video_id"])
    duration = meta["duration_s"]
    retina_cents = cfg.prices.index_cents(duration)
    memo = get_memo()
    memo.upsert_video(
        VIDEO_ID, "Big Buck Bunny", duration,
        tl_video_id=st["tl_video_id"], asset_id=st["asset_id"],
        source_url=BBB_URL, retina_cost_cents=retina_cents,
        media_file=BBB_FILE.name,
    )
    print(f"video node: {VIDEO_ID} — {duration:.0f}s, retina cost {retina_cents:.1f}¢")
    print("seed complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
