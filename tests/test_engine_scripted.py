"""Engine end-to-end with a scripted agent (no LLM, no network, no spend)."""

import asyncio

import pytest
from conftest import FakePerception, make_run

import fovea.engine as engine_mod
from fovea.engine import Engine
from fovea.events import EventBus
from fovea.ledger import SessionGuard
from fovea.planner import build_tools


class ScriptedAgent:
    """Replays a plausible saccade-loop session against the real tools."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.tools = {t.tool_spec["name"]: t for t in build_tools(ctx)}

    def fixture_video(self):
        # pin the test fixture; the live seeded corpus (bbb) may share the graph
        return next(v["id"] for v in self.ctx.roster if v["id"].startswith("tv_"))

    async def stream_async(self, task):
        t = self.tools
        yield {"data": "Thinking about the question..."}
        t["revise_belief"](answer="Unsure; likely a fruit event.", confidence=0.3, note="prior")
        t["glance"](query="apple event", rationale="locate candidate span")
        out = t["saccade"](video_id=self.fixture_video(), start_s=10, end_s=30,
                          question="what exactly happens?", rationale="test hypothesis")
        obs_id = out.split("]")[0].strip("[")
        t["revise_belief"](answer="A rabbit picks up an apple.", confidence=0.7, note="seen once")
        t["verify_fact"](obs_id=obs_id, claim_query="rabbit apple", rationale="load-bearing")
        t["revise_belief"](answer="A rabbit picks up a red apple.", confidence=0.85,
                           note="two routes agree")
        t["finalize"](answer="A rabbit picks up a red apple while a bird watches.",
                      confidence=0.85,
                      citations=[{"obs_id": obs_id, "claim": "rabbit picks up apple"}],
                      stop_reason="confident")
        yield {"data": "Done."}


@pytest.fixture
def engine(memo, guard):
    bus = EventBus()
    return Engine(memo=memo, perception=FakePerception(), bus=bus, guard=guard)


def test_ask_full_loop(engine, memo, test_video, cleanup, monkeypatch):
    monkeypatch.setattr(engine_mod, "build_agent", lambda ctx: ScriptedAgent(ctx))
    run = make_run(cleanup)
    res = asyncio.run(engine.ask("What does the rabbit do?", budget_cents=10.0, run=run))

    assert res["confidence"] == 0.85
    assert res["stop_reason"] == "confident"
    assert "apple" in res["answer"]
    assert res["integrity"]["citations_valid"] == 1
    assert res["integrity"]["has_verified_support"] is True
    # spend: glance 0.5 + saccade 20s=0.7 + verify 0.5 = 1.7
    assert res["spent_cents"] == pytest.approx(1.7)
    assert [p["confidence"] for p in res["curve"]] == [0.3, 0.7, 0.85]
    # curve x-axis is cents and non-decreasing
    xs = [p["spent_cents"] for p in res["curve"]]
    assert xs == sorted(xs)
    # events tell the story in order
    types = [e.type for e in engine.bus.run_events(run)]
    for needed in ["ask_start", "glance_result", "saccade_result", "verify_result",
                   "belief", "final", "receipt"]:
        assert needed in types
    # question persisted
    rows = memo.run("MATCH (q:Q {id:$id}) RETURN q.spent_cents AS s, q.confidence AS c",
                    id=res["question_id"])
    assert rows and rows[0]["c"] == 0.85
    # coverage now nonzero
    assert res["coverage"][test_video]["foveated_s"] >= 20.0


def test_second_ask_reuses_memory(engine, memo, test_video, cleanup, monkeypatch):
    monkeypatch.setattr(engine_mod, "build_agent", lambda ctx: ScriptedAgent(ctx))
    r1 = make_run(cleanup)
    asyncio.run(engine.ask("What does the rabbit do?", budget_cents=10.0, run=r1))

    class LazyAgent(ScriptedAgent):
        async def stream_async(self, task):
            assert "prior observation" in task  # recall digest reached the prompt
            # engine-digest recalls must be citable — the agent never called
            # the recall_memory tool here
            assert self.ctx.reused_obs, "digest hits should populate reused_obs"
            self.tools["revise_belief"](answer="Rabbit picks up an apple (from memory).",
                                        confidence=0.7, note="memo only")
            self.tools["finalize"](answer="A rabbit picks up a red apple (memo).",
                                   confidence=0.7,
                                   citations=[{"obs_id": next(iter(self.ctx.reused_obs)),
                                               "claim": "from memory"}],
                                   stop_reason="confident")
            yield {"data": "answered from memory"}

    monkeypatch.setattr(engine_mod, "build_agent", lambda ctx: LazyAgent(ctx))
    r2 = make_run(cleanup)
    res2 = asyncio.run(engine.ask("What fruit does the rabbit hold?", budget_cents=10.0, run=r2))
    assert res2["recall_hits"] >= 1
    assert res2["spent_cents"] == 0.0  # answered entirely from memory
    assert res2["session"]["saved_cents"] > 0
    # the digest-recalled citation must be VALID, not "fabricated"
    assert res2["integrity"]["citations_valid"] == 1
    assert res2["integrity"]["citations_bogus"] == []
    assert res2["reused_cited_cents"] > 0


def test_unfinalized_run_synthesizes_final(engine, memo, test_video, cleanup, monkeypatch):
    class ForgetfulAgent(ScriptedAgent):
        async def stream_async(self, task):
            self.tools["revise_belief"](answer="partial", confidence=0.5, note="only step")
            yield {"data": "…stops abruptly"}

    monkeypatch.setattr(engine_mod, "build_agent", lambda ctx: ForgetfulAgent(ctx))
    run = make_run(cleanup)
    res = asyncio.run(engine.ask("Whatever?", budget_cents=10.0, run=run))
    assert res["answer"] == "partial"
    assert res["stop_reason"] in ("model_stopped", "budget_exhausted")
    assert res["unresolved"] == ["run ended without finalize"]


def test_compare_disables_recall(engine, memo, test_video, cleanup, monkeypatch):
    seen_tasks = []

    class ProbeAgent(ScriptedAgent):
        async def stream_async(self, task):
            seen_tasks.append(task)
            # the recall TOOL must also be dead in compare arms
            out = self.tools["recall_memory"](query="apple")
            assert "DISABLED" in out
            self.tools["finalize"](answer="x", confidence=0.5, citations=[])
            yield {"data": "ok"}

    monkeypatch.setattr(engine_mod, "build_agent", lambda ctx: ProbeAgent(ctx))
    res = asyncio.run(engine.compare("Compare question?", budgets=(2.0, 5.0)))
    cleanup["runs"].extend([r["run"] for r in res["runs"]])
    assert len(res["runs"]) == 2
    assert all("memory disabled" in t for t in seen_tasks)
    assert res["runs"][0]["run"].startswith("cmpA_")
    assert [e.type for e in engine.bus.history].count("compare_done") >= 1


def test_budget_clamped_to_session_remaining(memo, test_video, cleanup, monkeypatch):
    guard = SessionGuard(cap_cents=2.0)
    eng = Engine(memo=memo, perception=FakePerception(), bus=EventBus(), guard=guard)

    class NoopAgent(ScriptedAgent):
        async def stream_async(self, task):
            self.tools["finalize"](answer="x", confidence=0.3, citations=[])
            yield {"data": "ok"}

    monkeypatch.setattr(engine_mod, "build_agent", lambda ctx: NoopAgent(ctx))
    run = make_run(cleanup)
    res = asyncio.run(eng.ask("Q?", budget_cents=50.0, run=run))
    starts = [e for e in eng.bus.run_events(run) if e.type == "ask_start"]
    assert starts[0].payload["budget_cents"] == 2.0
    assert starts[0].payload["clamped"] is True
