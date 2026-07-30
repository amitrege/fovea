"""The priced perception oracle: every TwelveLabs call, wrapped with its cost.

The planner charges the meter BEFORE calling and refunds on failure. This
module never touches the meter — it quotes prices and perceives.
"""

import json
import time
from typing import Any, Protocol

from twelvelabs import TwelveLabs

from .config import cfg


class PerceptionError(Exception):
    pass


def _extract_vector(obj: Any, _depth: int = 0) -> list[float] | None:
    """Walk an SDK response for the first plausible float vector."""
    if _depth > 6 or obj is None:
        return None
    if isinstance(obj, list):
        if len(obj) >= 64 and all(isinstance(x, (int, float)) for x in obj[:8]):
            return [float(x) for x in obj]
        for item in obj[:4]:
            v = _extract_vector(item, _depth + 1)
            if v:
                return v
        return None
    if hasattr(obj, "__dict__") or hasattr(obj, "model_fields"):
        fields = getattr(obj, "model_fields", None)
        names = list(fields.keys()) if fields else [k for k in vars(obj) if not k.startswith("_")]
        for name in names:
            v = _extract_vector(getattr(obj, name, None), _depth + 1)
            if v:
                return v
    return None


class Perception(Protocol):
    def glance(self, query: str, index_id: str, page_limit: int = 8) -> list[dict]: ...
    def saccade(self, video: dict, start_s: float, end_s: float, prompt: str) -> str: ...
    def verify(self, claim_query: str, tl_video_id: str, index_id: str,
               start_s: float, end_s: float, slack_s: float = 8.0) -> tuple[bool, list[dict]]: ...
    def embed_text(self, text: str) -> list[float] | None: ...


class RealPerception:
    def __init__(self, api_key: str | None = None):
        self._api_key = api_key or cfg.tl_api_key
        if not self._api_key:
            raise PerceptionError("TWELVELABS_API_KEY not set")
        self._embeds_ok: bool | None = None  # tri-state: unknown/ok/broken

    def _client(self) -> TwelveLabs:
        # SDK default timeout is 600s — one hung call would freeze a live demo.
        return TwelveLabs(api_key=self._api_key, timeout=90)

    # ── the retina: cheap peripheral search ───────────────────────────────
    def glance(self, query: str, index_id: str, page_limit: int = 8) -> list[dict]:
        from itertools import islice

        with self._client() as c:
            pager = c.search.query(
                index_id=index_id,
                query_text=query,
                search_options=["visual", "audio"],
                group_by="clip",
                page_limit=page_limit,
            )
            # islice: list(pager) would auto-fetch every page (extra HTTP calls)
            items = list(islice(pager, page_limit))
        return [
            {
                "tl_video_id": it.video_id,
                "start_s": float(it.start or 0),
                "end_s": float(it.end or 0),
                "rank": it.rank,
                "transcription": getattr(it, "transcription", None),
            }
            for it in items
        ]

    # ── the fovea: expensive close look at a clip ─────────────────────────
    def saccade(self, video: dict, start_s: float, end_s: float, prompt: str) -> str:
        from twelvelabs.types.video_context import VideoContext_AssetId, VideoContext_Url

        if video.get("asset_id"):
            ctx = VideoContext_AssetId(type="asset_id", asset_id=video["asset_id"])
        elif video.get("source_url"):
            ctx = VideoContext_Url(type="url", url=video["source_url"])
        else:
            raise PerceptionError(f"video {video.get('id')} has neither asset_id nor source_url")

        with self._client() as c:
            resp = c.analyze(
                model_name="pegasus1.5",
                video=ctx,
                prompt=prompt,
                temperature=0.2,
                max_tokens=1024,
                start_time=float(start_s),
                end_time=float(end_s),
            )
        data = getattr(resp, "data", None)
        if not data:
            raise PerceptionError(f"empty saccade response: {resp}")
        return str(data)

    # ── cross-model witness: Marengo asked to confirm a Pegasus claim ─────
    def verify(self, claim_query: str, tl_video_id: str, index_id: str,
               start_s: float, end_s: float, slack_s: float = 8.0) -> tuple[bool, list[dict]]:
        """Marengo search has no per-hit score in v1.3, so agreement is geometric —
        kept honest by tight slack and a rank floor: the claim must be one of
        Marengo's TOP hits AND land on the observed span, not merely somewhere
        in the same video."""
        hits = self.glance(claim_query, index_id, page_limit=10)
        ours = [h for h in hits if h["tl_video_id"] == tl_video_id]
        lo, hi = start_s - slack_s, end_s + slack_s
        agreeing = [h for h in ours
                    if h["start_s"] <= hi and h["end_s"] >= lo and (h["rank"] or 99) <= 5]
        return (len(agreeing) > 0, agreeing or ours)

    # ── memory in the same space the eye sees with ────────────────────────
    def embed_text(self, text: str) -> list[float] | None:
        if not cfg.embeds_enabled or self._embeds_ok is False:
            return None
        try:
            with self._client() as c:
                resp = c.embed.create(model_name=cfg.embed_model, text=text[:500])
            vec = _extract_vector(resp)
            self._embeds_ok = vec is not None
            return vec
        except Exception:
            self._embeds_ok = False
            return None

    # ── ingest helpers (seed script) ──────────────────────────────────────
    def create_retina_index(self, name: str) -> str:
        with self._client() as c:
            for ix in c.indexes.list():
                if getattr(ix, "index_name", None) == name:
                    return ix.id
            ix = c.indexes.create(
                index_name=name,
                models=[{"model_name": "marengo3.0", "model_options": ["visual", "audio"]}],
            )
            return ix.id

    def ingest(self, index_id: str, video_url: str | None = None,
               video_file: str | None = None, poll_s: float = 15.0,
               timeout_s: float = 2400.0) -> dict:
        with self._client() as c:
            if video_file:
                with open(video_file, "rb") as f:
                    task = c.tasks.create(index_id=index_id, video_file=f)
            else:
                task = c.tasks.create(index_id=index_id, video_url=video_url)
            task_id = task.id
            t0 = time.time()
            while True:
                cur = c.tasks.retrieve(task_id=task_id)
                status = getattr(cur, "status", "?")
                if status == "ready":
                    return {"task_id": task_id, "tl_video_id": str(cur.video_id)}
                if status in ("failed", "error"):
                    raise PerceptionError(f"ingest failed: {status}: {cur}")
                if time.time() - t0 > timeout_s:
                    raise PerceptionError(f"ingest timeout after {timeout_s}s (status={status})")
                time.sleep(poll_s)

    def upload_asset(self, path: str, poll_s: float = 5.0, timeout_s: float = 600.0) -> str:
        with self._client() as c:
            with open(path, "rb") as f:
                asset = c.assets.create(file=f, method="direct")
            asset_id = str(asset.id if hasattr(asset, "id") else getattr(asset, "asset_id", asset))
            # Uploads validate asynchronously (API change 2026-07-07): poll to ready.
            t0 = time.time()
            while True:
                cur = c.assets.retrieve(asset_id)
                status = str(getattr(cur, "status", "ready"))
                if status == "ready":
                    return asset_id
                if status == "failed":
                    raise PerceptionError(f"asset upload failed: {cur}")
                if time.time() - t0 > timeout_s:
                    raise PerceptionError(f"asset polling timeout (status={status})")
                time.sleep(poll_s)

    def video_meta(self, index_id: str, tl_video_id: str) -> dict:
        with self._client() as c:
            v = c.indexes.videos.retrieve(index_id=index_id, video_id=tl_video_id)
        sm = getattr(v, "system_metadata", None)
        return {
            "duration_s": float(getattr(sm, "duration", 0) or 0),
            "filename": getattr(sm, "filename", None),
            "width": getattr(sm, "width", None),
            "height": getattr(sm, "height", None),
        }
