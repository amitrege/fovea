"""Shared fixtures. Real local Neo4j (free); fake TwelveLabs (deterministic)."""

import math
import uuid

import pytest

from fovea.events import EventBus
from fovea.ledger import CostMeter, SessionGuard
from fovea.memo import MemoGraph
from fovea.perception import PerceptionError


class FakePerception:
    """Deterministic stand-in for TwelveLabs. Test bunny world:
    tl_test video is 100s; an apple event lives at 10-18s; a chase at 40-47s."""

    def __init__(self, embed_dim: int | None = None):
        self.embed_dim = embed_dim
        self.fail_next: str | None = None
        self.calls: list[tuple] = []

    def _maybe_fail(self, kind: str):
        if self.fail_next == kind:
            self.fail_next = None
            raise PerceptionError(f"injected {kind} failure")

    def glance(self, query, index_id, page_limit=8):
        self.calls.append(("glance", query))
        self._maybe_fail("glance")
        return [
            {"tl_video_id": "tl_test_1", "start_s": 10.0, "end_s": 18.0, "rank": 1,
             "transcription": None},
            {"tl_video_id": "tl_test_1", "start_s": 40.0, "end_s": 47.0, "rank": 2,
             "transcription": None},
        ][:page_limit]

    def saccade(self, video, start_s, end_s, prompt):
        self.calls.append(("saccade", video.get("id"), start_s, end_s))
        self._maybe_fail("saccade")
        if not video.get("asset_id") and not video.get("source_url"):
            raise PerceptionError("no source")
        return (f"A grey rabbit picks up a red apple and a bird watches, "
                f"between {start_s:.0f}s and {end_s:.0f}s.")

    def verify(self, claim_query, tl_video_id, index_id, start_s, end_s, slack_s=20.0):
        self.calls.append(("verify", claim_query))
        self._maybe_fail("verify")
        agree = "apple" in claim_query.lower()
        hits = [{"tl_video_id": tl_video_id, "start_s": start_s, "end_s": end_s, "rank": 1,
                 "transcription": None}] if agree else []
        return agree, hits

    def embed_text(self, text):
        if not self.embed_dim:
            return None
        # deterministic unit vector from char codes
        raw = [float((ord(c) % 23) + 1) for c in (text or "x")[: self.embed_dim]]
        raw += [1.0] * (self.embed_dim - len(raw))
        norm = math.sqrt(sum(x * x for x in raw))
        return [x / norm for x in raw]


@pytest.fixture(scope="session")
def memo():
    m = MemoGraph()
    m.ensure_schema()
    yield m
    m.close()


@pytest.fixture
def cleanup(memo):
    """Collects test node handles; deletes them after each test."""
    created = {"videos": [], "runs": [], "qids": []}
    yield created
    for vid in created["videos"]:
        memo.run("MATCH (v:Video {id:$id}) DETACH DELETE v", id=vid)
    for run in created["runs"]:
        memo.run("MATCH (o:Obs) WHERE o.run = $r DETACH DELETE o", r=run)
        memo.run("MATCH (q:Q) WHERE q.run = $r DETACH DELETE q", r=run)
    for qid in created["qids"]:
        memo.run("MATCH (q:Q {id:$id}) DETACH DELETE q", id=qid)
    memo.run("MATCH (e:Ent) WHERE e.name STARTS WITH 'testent' DETACH DELETE e")


@pytest.fixture
def test_video(memo, cleanup):
    vid = f"tv_{uuid.uuid4().hex[:6]}"
    memo.upsert_video(vid, "Test Bunny", 100.0, tl_video_id="tl_test_1",
                      asset_id="asset_x", retina_cost_cents=7.0)
    cleanup["videos"].append(vid)
    return vid


@pytest.fixture
def guard():
    return SessionGuard(cap_cents=1000.0)


@pytest.fixture
def bus():
    return EventBus()


def make_run(cleanup) -> str:
    run = f"trun_{uuid.uuid4().hex[:6]}"
    cleanup["runs"].append(run)
    return run


def make_qid(cleanup) -> str:
    qid = f"q_test_{uuid.uuid4().hex[:8]}"
    cleanup["qids"].append(qid)
    return qid
