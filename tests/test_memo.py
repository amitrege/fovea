import time

from conftest import make_qid, make_run

from fovea.memo import merge_intervals


def test_merge_intervals():
    assert merge_intervals([]) == []
    assert merge_intervals([(5, 10), (1, 3)]) == [(1, 3), (5, 10)]
    assert merge_intervals([(1, 5), (4, 9), (9, 12)]) == [(1, 12)]
    assert merge_intervals([(0, 2), (2, 4)]) == [(0, 4)]


def test_schema_idempotent(memo):
    memo.ensure_schema()
    memo.ensure_schema()  # no raise


def test_video_roster(memo, test_video):
    vids = {v["id"]: v for v in memo.videos()}
    assert test_video in vids
    v = vids[test_video]
    assert v["duration_s"] == 100.0
    assert v["tl_video_id"] == "tl_test_1"
    assert v["retina_cost_cents"] == 7.0


def test_obs_roundtrip_and_states(memo, test_video, cleanup):
    run, qid = make_run(cleanup), make_qid(cleanup)
    oid = memo.record_obs(qid, run, test_video, "saccade",
                          "the bird drops an apple on the rabbit", 1.05,
                          start_s=10.0, end_s=18.0, prompt="what happens?",
                          model="pegasus1.5", entities=["testent-bird", "testent-apple"])
    obs = memo.get_obs(oid)
    assert obs["state"] == "glanced"
    assert obs["video_id"] == test_video
    assert obs["start_s"] == 10.0
    memo.set_state(oid, "verified")
    assert memo.get_obs(oid)["state"] == "verified"
    # entity links exist
    rows = memo.run("MATCH (o:Obs {id:$id})-[:MENTIONS]->(e:Ent) RETURN collect(e.name) AS names", id=oid)
    assert set(rows[0]["names"]) == {"testent-bird", "testent-apple"}


def test_confirm_link(memo, test_video, cleanup):
    run, qid = make_run(cleanup), make_qid(cleanup)
    a = memo.record_obs(qid, run, test_video, "saccade", "apple falls", 1.0, start_s=10, end_s=14)
    b = memo.record_obs(qid, run, test_video, "verify", "marengo agrees", 0.5, start_s=10, end_s=14)
    memo.link(b, "CONFIRMS", a)
    rows = memo.run("MATCH (:Obs {id:$b})-[:CONFIRMS]->(o:Obs) RETURN o.id AS id", b=b)
    assert rows[0]["id"] == a


def test_coverage_math(memo, test_video, cleanup):
    run, qid = make_run(cleanup), make_qid(cleanup)
    # 10-20, 15-25 (overlap → 10-25), 50-60 ⇒ foveated 25s of 100s
    for s, e in [(10, 20), (15, 25), (50, 60)]:
        memo.record_obs(qid, run, test_video, "saccade", f"span {s}-{e}", 0.5, start_s=s, end_s=e)
    cov = memo.coverage(test_video, buckets=100)
    assert cov["foveated_s"] == 25.0
    assert cov["pct"] == 25.0
    assert len(cov["buckets"]) == 100
    assert cov["buckets"][12] == 1.0   # inside 10-25
    assert cov["buckets"][30] == 0.0   # untouched
    assert cov["buckets"][55] == 1.0   # inside 50-60
    assert len(cov["regions"]) == 3


def test_keyword_recall_ranks_by_hits(memo, test_video, cleanup):
    run, qid = make_run(cleanup), make_qid(cleanup)
    memo.record_obs(qid, run, test_video, "saccade",
                    "a red apple hits the squirrel near the tree", 1.0, start_s=30, end_s=40)
    memo.record_obs(qid, run, test_video, "saccade",
                    "clouds drift over the meadow", 1.0, start_s=60, end_s=70)
    hits = memo.recall("where does the apple hit the squirrel")
    assert hits, "expected keyword recall hits"
    assert "apple" in hits[0]["text"]
    texts = [h["text"] for h in hits]
    assert all("clouds" not in t for t in texts[:1])


def test_vector_recall(memo, test_video, cleanup):
    run, qid = make_run(cleanup), make_qid(cleanup)
    memo.ensure_vector_index(8)
    emb_a = [1.0, 0, 0, 0, 0, 0, 0, 0]
    emb_b = [0, 1.0, 0, 0, 0, 0, 0, 0]
    memo.record_obs(qid, run, test_video, "saccade", "zzqx unique alpha", 1.0,
                    start_s=1, end_s=5, embedding=emb_a)
    memo.record_obs(qid, run, test_video, "saccade", "zzqx unique beta", 1.0,
                    start_s=6, end_s=9, embedding=emb_b)
    got = []
    for _ in range(10):  # index population can lag briefly
        got = memo.recall("irrelevant words entirely", embedding=emb_a, min_score=0.9)
        if got:
            break
        time.sleep(0.5)
    assert got and got[0]["text"] == "zzqx unique alpha"


def test_reuse_savings_and_totals(memo, test_video, cleanup):
    run, q1, q2, q3 = make_run(cleanup), make_qid(cleanup), make_qid(cleanup), make_qid(cleanup)
    oid = memo.record_obs(q1, run, test_video, "saccade", "expensive fact zzqy", 2.5,
                          start_s=70, end_s=80)
    saved = memo.mark_reused(q2, [oid])
    assert saved == 2.5
    memo.record_question(q1, run, "what is zzqy?", 12.0, 2.5, 0.85, "answer", "confident")
    before = memo.session_totals()["saved_cents"]
    memo.mark_reused(q3, [oid])  # second question recalls the SAME obs
    after = memo.session_totals()["saved_cents"]
    assert after == before  # deduped: an obs counts its replacement value once
    cf = memo.eager_counterfactual()
    assert abs(cf["eager_3x_cents"] - cf["eager_1x_cents"] * 3) < 0.2  # independent rounding
    assert cf["total_cash_cents"] >= cf["retina_cents"]


def test_derive_state_from_links(memo, test_video, cleanup):
    run, qid = make_run(cleanup), make_qid(cleanup)
    a = memo.record_obs(qid, run, test_video, "saccade", "claim zz", 1.0, start_s=1, end_s=5)
    c1 = memo.record_obs(qid, run, test_video, "verify", "confirm 1", 0.5, start_s=1, end_s=5)
    memo.link(c1, "CONFIRMS", a)
    assert memo.derive_state(a) == "verified"
    d1 = memo.record_obs(qid, run, test_video, "verify", "contradict 1", 0.5, start_s=1, end_s=5)
    memo.link(d1, "CONTRADICTS", a)
    assert memo.derive_state(a) == "contested"  # 1v1 → contested
    for i in range(2):
        cx = memo.record_obs(qid, run, test_video, "verify", f"confirm {i+2}", 0.5, start_s=1, end_s=5)
        memo.link(cx, "CONFIRMS", a)
    assert memo.derive_state(a) == "verified"  # 3 confirms vs 1 contradict


def test_overlapping_obs(memo, test_video, cleanup):
    run, qid = make_run(cleanup), make_qid(cleanup)
    memo.record_obs(qid, run, test_video, "saccade", "span obs", 1.0, start_s=10, end_s=20)
    assert memo.overlapping_obs(test_video, 15, 25)
    assert not memo.overlapping_obs(test_video, 30, 40)
