"""Planner tools exercised directly (no LLM, no network, no spend)."""

import pytest
from conftest import FakePerception, make_qid, make_run

from fovea.ledger import CostMeter
from fovea.planner import RunCtx, build_tools, mmss


def make_ctx(memo, test_video, cleanup, guard, bus, budget=10.0, perception=None):
    run, qid = make_run(cleanup), make_qid(cleanup)
    roster = [v for v in memo.videos() if v["id"] == test_video]
    ctx = RunCtx(run=run, question_id=qid, question="test?",
                 meter=CostMeter(budget_cents=budget, guard=guard),
                 memo=memo, perception=perception or FakePerception(),
                 bus=bus, roster=roster)
    tools = {t.tool_spec["name"]: t for t in build_tools(ctx)}
    return ctx, tools


def test_mmss():
    assert mmss(0) == "00:00"
    assert mmss(75.9) == "01:15"
    assert mmss(None) == "?"


def test_revise_belief_builds_curve(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    t["revise_belief"](answer="probably an apple", confidence=0.3, note="prior")
    t["revise_belief"](answer="definitely an apple", confidence=0.7, note="saw it")
    assert [p["confidence"] for p in ctx.curve] == [0.3, 0.7]
    assert all(p["spent_cents"] == 0.0 for p in ctx.curve)
    assert [e.type for e in bus.run_events(ctx.run)].count("belief") == 2


def test_glance_records_and_charges(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t["glance"](query="apple falls", rationale="locate the event")
    assert ctx.meter.spent_cents == 0.5
    assert "hit(s)" in out and "budget:" in out
    assert test_video in out  # tl id mapped to our video id
    assert len(ctx.created_obs) == 1
    types = [e.type for e in bus.run_events(ctx.run)]
    assert "glance_start" in types and "glance_result" in types


def test_saccade_records_span_and_charges_by_duration(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t["saccade"](video_id=test_video, start_s=10, end_s=40,
                       question="what happens?", rationale="hypothesis: apple event")
    assert "SEEN in" in out and "rabbit" in out
    assert ctx.meter.spent_cents == pytest.approx(1.05)  # 30s @ 2.1¢/min
    cov = memo.coverage(test_video)
    assert cov["foveated_s"] == 30.0
    assert ctx.saccade_spans == [(test_video, 10.0, 40.0)]


def test_saccade_clamps(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus, budget=50)
    t["saccade"](video_id=test_video, start_s=95, end_s=300,
                 question="q", rationale="r")  # end beyond 100s video
    (vid, s, e) = ctx.saccade_spans[0]
    assert e <= 100.0  # NEVER past duration — the API 400s on end > duration
    assert e - s >= 4.0
    t2 = t["saccade"](video_id=test_video, start_s=50, end_s=51, question="q", rationale="r")
    (_, s2, e2) = ctx.saccade_spans[1]
    assert e2 - s2 >= 4.0  # padded to minimum


def test_saccade_start_beyond_duration(memo, test_video, cleanup, guard, bus):
    """A hallucinated start past the end slides back into the video."""
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t["saccade"](video_id=test_video, start_s=250, end_s=260, question="q", rationale="r")
    (_, s, e) = ctx.saccade_spans[0]
    assert 0 <= s < e <= 100.0
    assert "SEEN" in out


def test_inhibition_of_return(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    t["saccade"](video_id=test_video, start_s=10, end_s=30, question="q", rationale="r")
    out = t["saccade"](video_id=test_video, start_s=12, end_s=28, question="q2", rationale="r2")
    assert "INHIBITION OF RETURN" in out
    assert len(ctx.saccade_spans) == 1  # second one refused
    # non-overlapping is fine
    out3 = t["saccade"](video_id=test_video, start_s=60, end_s=80, question="q3", rationale="r3")
    assert "SEEN in" in out3


def test_budget_refusal_no_charge(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus, budget=1.0)
    out = t["saccade"](video_id=test_video, start_s=0, end_s=60,
                       question="q", rationale="r")  # 60s = 2.1¢ > 1¢
    assert "BUDGET REFUSED" in out
    assert ctx.meter.spent_cents == 0.0
    assert ctx.saccade_spans == []


def test_perception_failure_refunds(memo, test_video, cleanup, guard, bus):
    fp = FakePerception()
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus, perception=fp)
    fp.fail_next = "saccade"
    out = t["saccade"](video_id=test_video, start_s=10, end_s=30, question="q", rationale="r")
    assert "Saccade failed" in out and "Not charged" in out
    assert ctx.meter.spent_cents == 0.0
    assert any(e.type == "error" for e in bus.run_events(ctx.run))


def test_verify_agree_and_contest(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t["saccade"](video_id=test_video, start_s=10, end_s=30, question="q", rationale="r")
    obs_id = out.split("]")[0].strip("[")
    ok = t["verify_fact"](obs_id=obs_id, claim_query="red apple drops", rationale="load-bearing")
    assert "VERIFIED" in ok
    assert memo.get_obs(obs_id)["state"] == "verified"
    out2 = t["saccade"](video_id=test_video, start_s=60, end_s=80, question="q", rationale="r")
    obs2 = out2.split("]")[0].strip("[")
    bad = t["verify_fact"](obs_id=obs2, claim_query="purple elephant dances", rationale="check")
    assert "CONTESTED" in bad
    assert memo.get_obs(obs2)["state"] == "contested"


def test_verify_refutes_direction(memo, test_video, cleanup, guard, bus):
    """A rival hypothesis that IS found must contest; a rival NOT found must
    NOT upgrade to verified (strawman-refutation exploit)."""
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t["saccade"](video_id=test_video, start_s=10, end_s=30, question="q", rationale="r")
    obs_id = out.split("]")[0].strip("[")
    # rival claim contains "apple" → FakePerception finds it → obs contested
    res = t["verify_fact"](obs_id=obs_id, claim_query="apple violent revenge",
                           rationale="rival reading", expect="refutes")
    assert "CONTESTED" in res
    assert memo.get_obs(obs_id)["state"] == "contested"
    # rival claim NOT found → obs merely survives; absence of a strawman ≠ proof
    out2 = t["saccade"](video_id=test_video, start_s=60, end_s=80, question="q", rationale="r")
    obs2 = out2.split("]")[0].strip("[")
    res2 = t["verify_fact"](obs_id=obs2, claim_query="purple elephant dances",
                            rationale="rival reading", expect="refutes")
    assert "UNCHANGED" in res2 and "not upgraded" in res2
    assert memo.get_obs(obs2)["state"] == "glanced"


def test_contested_is_sticky_and_needs_two_supports(memo, test_video, cleanup, guard, bus):
    """State derives from evidence counts: one confirm cannot flip a contest."""
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t["saccade"](video_id=test_video, start_s=10, end_s=30, question="q", rationale="r")
    obs_id = out.split("]")[0].strip("[")
    # contradiction first (rival found: claim contains "apple")
    t["verify_fact"](obs_id=obs_id, claim_query="apple rival", rationale="r", expect="refutes")
    assert memo.get_obs(obs_id)["state"] == "contested"
    # one support does NOT flip it (1 confirm vs 1 contradict)
    t["verify_fact"](obs_id=obs_id, claim_query="red apple", rationale="r", expect="supports")
    assert memo.get_obs(obs_id)["state"] == "contested"
    # verify cap: third check this run is refused
    res = t["verify_fact"](obs_id=obs_id, claim_query="apple again", rationale="r")
    assert "VERIFY CAP" in res


def test_finalize_only_once(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t["saccade"](video_id=test_video, start_s=10, end_s=30, question="q", rationale="r")
    obs_id = out.split("]")[0].strip("[")
    t["finalize"](answer="first", confidence=0.7,
                  citations=[{"obs_id": obs_id, "claim": "x"},
                             {"obs_id": "obs_fake", "claim": "y"}])
    first = ctx.finalized
    res = t["finalize"](answer="washed", confidence=0.95, citations=[{"obs_id": obs_id, "claim": "x"}])
    assert "Already finalized" in res
    assert ctx.finalized is first  # the flagged ledger stands
    assert ctx.finalized["integrity"]["citations_bogus"] == ["obs_fake"]


def test_confidence_snaps_to_rubric(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    t["revise_belief"](answer="a", confidence=0.62, note="off-rubric")
    assert ctx.curve[0]["confidence"] == 0.7
    t["finalize"](answer="a", confidence=0.83, citations=[])
    assert ctx.finalized["confidence"] == 0.85


def test_citations_restricted_to_this_run(memo, test_video, cleanup, guard, bus):
    """Graph nodes never recalled this run are not citable evidence."""
    from conftest import make_qid, make_run

    other_q, other_run = make_qid(cleanup), make_run(cleanup)
    foreign = memo.record_obs(other_q, other_run, test_video, "saccade",
                              "foreign obs zzq", 1.0, start_s=90, end_s=95)
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    t["finalize"](answer="x", confidence=0.5,
                  citations=[{"obs_id": foreign, "claim": "never recalled"}])
    assert ctx.finalized["integrity"]["citations_bogus"] == [foreign]


def test_finalize_integrity(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t["saccade"](video_id=test_video, start_s=10, end_s=30, question="q", rationale="r")
    obs_id = out.split("]")[0].strip("[")
    t["finalize"](answer="An apple falls.", confidence=0.95,
                  citations=[{"obs_id": obs_id, "claim": "apple falls"},
                             {"obs_id": "obs_fabricated1", "claim": "made up"}],
                  stop_reason="confident")
    f = ctx.finalized
    assert f["integrity"]["citations_valid"] == 1
    assert f["integrity"]["citations_bogus"] == ["obs_fabricated1"]
    assert f["integrity"]["unverified_high_confidence"] is True  # 0.95, nothing verified


def test_finalize_verified_support_clears_flag(memo, test_video, cleanup, guard, bus):
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t["saccade"](video_id=test_video, start_s=10, end_s=30, question="q", rationale="r")
    obs_id = out.split("]")[0].strip("[")
    t["verify_fact"](obs_id=obs_id, claim_query="apple", rationale="verify")
    t["finalize"](answer="An apple falls.", confidence=0.95,
                  citations=[{"obs_id": obs_id, "claim": "apple falls"}])
    assert ctx.finalized["integrity"]["unverified_high_confidence"] is False
    assert ctx.finalized["integrity"]["has_verified_support"] is True


def test_recall_memory_reuses_prior_perception(memo, test_video, cleanup, guard, bus):
    ctx1, t1 = make_ctx(memo, test_video, cleanup, guard, bus)
    t1["saccade"](video_id=test_video, start_s=10, end_s=30,
                  question="what fruit?", rationale="r")
    ctx2, t2 = make_ctx(memo, test_video, cleanup, guard, bus)
    out = t2["recall_memory"](query="rabbit apple")
    assert "memo hit" in out
    assert ctx2.meter.spent_cents == 0.0  # FakePerception embeds → None → free
    assert len(ctx2.reused_obs) >= 1


def test_tool_limit(memo, test_video, cleanup, guard, bus, monkeypatch):
    from types import SimpleNamespace

    import fovea.planner as planner_mod
    real = planner_mod.cfg
    patched = SimpleNamespace(
        prices=real.prices, retina_index_id=real.retina_index_id,
        saccade_min_s=real.saccade_min_s, saccade_max_s=real.saccade_max_s,
        max_tool_calls=2, confidence_target=real.confidence_target)
    monkeypatch.setattr(planner_mod, "cfg", patched)
    ctx, t = make_ctx(memo, test_video, cleanup, guard, bus)
    t["revise_belief"](answer="a", confidence=0.3, note="1")
    t["revise_belief"](answer="b", confidence=0.3, note="2")
    out = t["revise_belief"](answer="c", confidence=0.3, note="3")
    assert "TOOL LIMIT" in out
