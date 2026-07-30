"""The memo graph: Neo4j as the memo table of a priced perception oracle.

Nothing here is an archive of the video. Every node exists because a question
paid for it. Coverage is therefore a map of curiosity, not of content.
"""

import math
import re
import threading
import time
import uuid
from typing import Any

from neo4j import GraphDatabase

from .config import cfg

_STOP = frozenset(
    "the a an and or of in on at to for with is are was were be been what which "
    "who whom this that these those it its do does did how why when where from "
    "about into over under again there here then than so if not no yes".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9']+", text.lower()) if len(t) > 2 and t not in _STOP]


def merge_intervals(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not spans:
        return []
    spans = sorted((min(s, e), max(s, e)) for s, e in spans)
    out = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


class MemoGraph:
    def __init__(self, uri: str | None = None, auth: tuple | None = None, database: str | None = None):
        self._driver = GraphDatabase.driver(
            uri or cfg.neo4j_uri, auth=auth or (cfg.neo4j_user, cfg.neo4j_password)
        )
        self._db = database or cfg.neo4j_database
        self._lock = threading.Lock()
        self._vector_index: str | None = None
        self._vector_ready: set[str] = set()

    def close(self) -> None:
        self._driver.close()

    def run(self, query: str, **params) -> list[dict]:
        with self._lock, self._driver.session(database=self._db) as s:
            return [r.data() for r in s.run(query, params)]

    # ── schema ────────────────────────────────────────────────────────────
    def ensure_schema(self) -> None:
        for q in (
            "CREATE CONSTRAINT video_id IF NOT EXISTS FOR (v:Video) REQUIRE v.id IS UNIQUE",
            "CREATE CONSTRAINT obs_id IF NOT EXISTS FOR (o:Obs) REQUIRE o.id IS UNIQUE",
            "CREATE CONSTRAINT q_id IF NOT EXISTS FOR (q:Q) REQUIRE q.id IS UNIQUE",
            "CREATE CONSTRAINT ent_name IF NOT EXISTS FOR (e:Ent) REQUIRE e.name IS UNIQUE",
        ):
            self.run(q)

    def ensure_vector_index(self, dim: int) -> str:
        """One vector index per dimension, each on its OWN property
        (embedding_<dim>) — Neo4j allows only one vector index per
        (label, property) pair, so sharing a property across dims breaks."""
        dim = int(dim)
        name = f"obs_vec_{dim}"
        if name in self._vector_ready:
            self._vector_index = name
            return name
        # OPTIONS does not accept query parameters; dim is int-sanitized above.
        self.run(
            f"CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (o:Obs) ON o.embedding_{dim} "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, "
            f"`vector.similarity_function`: 'cosine'}}}}"
        )
        # Index creation is async — wait until it is online before first use.
        try:
            self.run("CALL db.awaitIndex($name, 30)", name=name)
        except Exception:
            for _ in range(30):
                rows = self.run(
                    "SHOW INDEXES YIELD name, state WHERE name = $name RETURN state",
                    name=name,
                )
                if rows and rows[0]["state"] == "ONLINE":
                    break
                time.sleep(0.5)
        self._vector_ready.add(name)
        self._vector_index = name
        return name

    # ── videos ────────────────────────────────────────────────────────────
    def upsert_video(
        self,
        video_id: str,
        title: str,
        duration_s: float,
        tl_video_id: str | None = None,
        asset_id: str | None = None,
        source_url: str | None = None,
        retina_cost_cents: float = 0.0,
        media_file: str | None = None,
    ) -> None:
        self.run(
            "MERGE (v:Video {id: $id}) SET v.title=$title, v.duration_s=$dur, "
            "v.tl_video_id=$tl, v.asset_id=$asset, v.source_url=$url, "
            "v.retina_cost_cents=$cost, v.media_file=$media, v.fovea=true, "
            "v.created_at=coalesce(v.created_at, $now)",
            id=video_id, title=title, dur=duration_s, tl=tl_video_id,
            asset=asset_id, url=source_url, cost=retina_cost_cents,
            media=media_file, now=time.time(),
        )

    def videos(self) -> list[dict]:
        return self.run(
            "MATCH (v:Video) WHERE v.fovea = true "
            "RETURN v.id AS id, v.title AS title, v.duration_s AS duration_s, "
            "v.tl_video_id AS tl_video_id, v.asset_id AS asset_id, "
            "v.source_url AS source_url, v.retina_cost_cents AS retina_cost_cents, "
            "v.media_file AS media_file "
            "ORDER BY v.created_at"
        )

    # ── observations ──────────────────────────────────────────────────────
    def record_obs(
        self,
        question_id: str,
        run: str,
        video_id: str | None,
        kind: str,
        text: str,
        cents: float,
        start_s: float | None = None,
        end_s: float | None = None,
        prompt: str | None = None,
        model: str | None = None,
        state: str = "glanced",
        entities: list[str] | None = None,
        embedding: list[float] | None = None,
    ) -> str:
        obs_id = "obs_" + uuid.uuid4().hex[:10]
        self.run(
            "CREATE (o:Obs {id:$id, kind:$kind, text:$text, cents:$cents, at:$at, "
            "state:$state, start_s:$start, end_s:$end, prompt:$prompt, model:$model, "
            "run:$run, question_id:$qid})",
            id=obs_id, kind=kind, text=text[:4000], cents=cents, at=time.time(),
            state=state, start=start_s, end=end_s, prompt=prompt, model=model,
            run=run, qid=question_id,
        )
        if embedding:
            dim = len(embedding)
            self.ensure_vector_index(dim)
            self.run(f"MATCH (o:Obs {{id:$id}}) SET o.embedding_{int(dim)}=$emb",
                     id=obs_id, emb=embedding)
        if video_id:
            self.run(
                "MATCH (o:Obs {id:$id}) MATCH (v:Video {id:$vid}) MERGE (o)-[:OF]->(v)",
                id=obs_id, vid=video_id,
            )
        self.run(
            "MERGE (q:Q {id:$qid}) WITH q MATCH (o:Obs {id:$id}) MERGE (q)-[:CAUSED]->(o)",
            qid=question_id, id=obs_id,
        )
        for name in entities or []:
            n = name.strip().lower()
            if n:
                self.run(
                    "MERGE (e:Ent {name:$n}) WITH e MATCH (o:Obs {id:$id}) "
                    "MERGE (o)-[:MENTIONS]->(e)",
                    n=n, id=obs_id,
                )
        return obs_id

    def get_obs(self, obs_id: str) -> dict | None:
        rows = self.run(
            "MATCH (o:Obs {id:$id}) OPTIONAL MATCH (o)-[:OF]->(v:Video) "
            "RETURN o{.id, .kind, .text, .state, .cents, .start_s, .end_s, "
            ".prompt, .model, .run, .question_id, .at} AS o, v.id AS video_id",
            id=obs_id,
        )
        if not rows:
            return None
        d = dict(rows[0]["o"])
        d["video_id"] = rows[0]["video_id"]
        return d

    def set_state(self, obs_id: str, state: str) -> None:
        self.run("MATCH (o:Obs {id:$id}) SET o.state=$s", id=obs_id, s=state)

    def link(self, src_obs: str, rel: str, dst_obs: str) -> None:
        assert rel in ("CONFIRMS", "CONTRADICTS")
        self.run(
            f"MATCH (a:Obs {{id:$a}}) MATCH (b:Obs {{id:$b}}) MERGE (a)-[:{rel}]->(b)",
            a=src_obs, b=dst_obs,
        )

    def link_counts(self, obs_id: str) -> dict:
        rows = self.run(
            "MATCH (o:Obs {id:$id}) "
            "OPTIONAL MATCH (c:Obs)-[:CONFIRMS]->(o) WITH o, count(c) AS confirms "
            "OPTIONAL MATCH (d:Obs)-[:CONTRADICTS]->(o) "
            "RETURN confirms, count(d) AS contradicts",
            id=obs_id,
        )
        return rows[0] if rows else {"confirms": 0, "contradicts": 0}

    def derive_state(self, obs_id: str) -> str:
        """Epistemic state from accumulated evidence edges — not last-write-wins.
        A contradiction pins `contested` until confirms exceed contradicts by 2."""
        c = self.link_counts(obs_id)
        if c["contradicts"] > 0:
            state = "verified" if c["confirms"] >= c["contradicts"] + 2 else "contested"
        elif c["confirms"] > 0:
            state = "verified"
        else:
            state = "glanced"
        self.set_state(obs_id, state)
        return state

    def overlapping_obs(self, video_id: str, start_s: float, end_s: float) -> list[dict]:
        return [
            {**r["o"], "video_id": video_id}
            for r in self.run(
                "MATCH (o:Obs)-[:OF]->(v:Video {id:$vid}) "
                "WHERE o.start_s IS NOT NULL AND o.start_s < $end AND o.end_s > $start "
                "RETURN o{.id, .kind, .state, .cents, .start_s, .end_s} AS o",
                vid=video_id, start=start_s, end=end_s,
            )
        ]

    # ── recall ────────────────────────────────────────────────────────────
    def recall(
        self, question: str, embedding: list[float] | None = None, k: int = 8,
        min_score: float = 0.55,
    ) -> list[dict]:
        """Vector recall when an embedding is given (and index exists), else keyword."""
        if embedding:
            try:
                index_name = self.ensure_vector_index(len(embedding))
                rows = self.run(
                    f"CALL db.index.vector.queryNodes('{index_name}', $k, $emb) "
                    "YIELD node, score WHERE score >= $min "
                    "OPTIONAL MATCH (node)-[:OF]->(v:Video) "
                    "RETURN node{.id, .kind, .text, .state, .cents, .start_s, .end_s} AS o, "
                    "v.id AS video_id, score ORDER BY score DESC",
                    k=k, emb=embedding, min=min_score,
                )
            except Exception:
                rows = []  # index offline or dim mismatch — keyword fallback below
            out = []
            for r in rows:
                d = dict(r["o"]); d["video_id"] = r["video_id"]; d["score"] = round(r["score"], 3)
                out.append(d)
            if out:
                return out
        toks = _tokens(question)
        if not toks:
            return []
        rows = self.run(
            "MATCH (o:Obs) WHERE o.kind IN ['saccade','verify','glance'] "
            "WITH o, size([t IN $toks WHERE toLower(o.text) CONTAINS t]) AS hits "
            "WHERE hits > 0 OPTIONAL MATCH (o)-[:OF]->(v:Video) "
            "RETURN o{.id, .kind, .text, .state, .cents, .start_s, .end_s} AS o, "
            "v.id AS video_id, hits ORDER BY hits DESC, o.at DESC LIMIT $k",
            toks=toks, k=k,
        )
        out = []
        for r in rows:
            d = dict(r["o"]); d["video_id"] = r["video_id"]; d["score"] = r["hits"]
            out.append(d)
        return out

    def mark_reused(self, question_id: str, obs_ids: list[str]) -> float:
        """Link reuse; return replacement cents — counted only when the edge is
        CREATED, so repeat recalls of the same obs report 0 instead of
        re-booking the same savings."""
        saved = 0.0
        for oid in obs_ids:
            rows = self.run(
                "MERGE (q:Q {id:$qid}) WITH q MATCH (o:Obs {id:$oid}) "
                "MERGE (q)-[r:REUSED]->(o) ON CREATE SET r.new = true "
                "WITH o, coalesce(r.new, false) AS created, r "
                "REMOVE r.new "
                "RETURN CASE WHEN created THEN o.cents ELSE 0 END AS c",
                qid=question_id, oid=oid,
            )
            if rows and rows[0]["c"]:
                saved += rows[0]["c"]
        return round(saved, 3)

    # ── questions ─────────────────────────────────────────────────────────
    def record_question(
        self, question_id: str, run: str, text: str, budget_cents: float,
        spent_cents: float, confidence: float | None, answer: str | None,
        stop_reason: str | None,
    ) -> None:
        self.run(
            "MERGE (q:Q {id:$id}) SET q.run=$run, q.text=$text, q.budget_cents=$b, "
            "q.spent_cents=$s, q.confidence=$c, q.answer=$a, q.stop_reason=$sr, "
            "q.at=coalesce(q.at, $now)",
            id=question_id, run=run, text=text, b=budget_cents, s=spent_cents,
            c=confidence, a=answer, sr=stop_reason, now=time.time(),
        )

    # ── coverage & totals ─────────────────────────────────────────────────
    def coverage(self, video_id: str, buckets: int = 120) -> dict:
        vrows = self.run("MATCH (v:Video {id:$id}) RETURN v.duration_s AS d", id=video_id)
        duration = (vrows[0]["d"] if vrows else 0) or 0
        rows = self.run(
            "MATCH (o:Obs)-[:OF]->(v:Video {id:$id}) "
            "WHERE o.kind IN ['saccade','verify'] AND o.start_s IS NOT NULL "
            "RETURN o.start_s AS s, o.end_s AS e, o.kind AS kind, o.state AS state, "
            "o.id AS id, o.question_id AS qid",
            id=video_id,
        )
        spans = merge_intervals([(r["s"], r["e"] or r["s"]) for r in rows])
        foveated = sum(e - s for s, e in spans)
        heat = [0.0] * buckets
        if duration > 0:
            per = duration / buckets
            for s, e in spans:
                b0 = max(0, min(buckets - 1, int(s / per)))
                b1 = max(0, min(buckets - 1, int(max(s, e - 1e-9) / per)))
                for b in range(b0, b1 + 1):
                    lo, hi = b * per, (b + 1) * per
                    overlap = max(0.0, min(e, hi) - max(s, lo))
                    heat[b] = min(1.0, heat[b] + overlap / per)
        return {
            "video_id": video_id,
            "duration_s": duration,
            "buckets": [round(h, 3) for h in heat],
            "foveated_s": round(foveated, 1),
            "pct": round(100.0 * foveated / duration, 2) if duration else 0.0,
            "regions": [
                {"id": r["id"], "start_s": r["s"], "end_s": r["e"], "kind": r["kind"],
                 "state": r["state"], "question_id": r["qid"]}
                for r in rows
            ],
        }

    def session_totals(self) -> dict:
        spend = self.run(
            "MATCH (o:Obs) RETURN o.kind AS kind, count(o) AS n, sum(o.cents) AS cents"
        )
        # each observation counts its replacement value ONCE, however many
        # questions recalled it — summing per-edge would inflate "saved"
        saved = self.run(
            "MATCH (o:Obs) WHERE EXISTS { MATCH (:Q)-[:REUSED]->(o) } "
            "RETURN sum(o.cents) AS c, count(o) AS n"
        )
        retina = self.run(
            "MATCH (v:Video) WHERE v.fovea = true "
            "RETURN sum(v.retina_cost_cents) AS c, sum(v.duration_s) AS d"
        )
        questions = self.run(
            "MATCH (q:Q) WHERE q.text IS NOT NULL RETURN count(q) AS n, sum(q.spent_cents) AS c"
        )
        states = self.run("MATCH (o:Obs) RETURN o.state AS s, count(o) AS n")
        return {
            "by_kind": {r["kind"]: {"n": r["n"], "cents": round(r["cents"] or 0, 2)} for r in spend},
            "saved_cents": round((saved[0]["c"] or 0) if saved else 0, 2),
            "reused_n": (saved[0]["n"] or 0) if saved else 0,
            "retina_cents": round((retina[0]["c"] or 0) if retina else 0, 2),
            "corpus_s": (retina[0]["d"] or 0) if retina else 0,
            "questions_n": (questions[0]["n"] or 0) if questions else 0,
            "questions_cents": round((questions[0]["c"] or 0) if questions else 0, 2),
            "states": {r["s"]: r["n"] for r in states if r["s"]},
        }

    def eager_counterfactual(self) -> dict:
        """Honest comparison, both directions:
        - eager_1x: one Pegasus pass over every minute (captioning-only ETL)
        - eager_3x: caption + entities + relations (typical GraphRAG ingest)
        - our total cash INCLUDES the retina — it is not hidden.
        The retina (searchability) is a cost any queryable system pays; the
        avoidable cost is Pegasus minutes, which is what questions meter."""
        t = self.session_totals()
        corpus_min = (t["corpus_s"] or 0) / 60.0
        one_pass = corpus_min * cfg.prices.analyze_per_min
        avg_q = (t["questions_cents"] / t["questions_n"]) if t["questions_n"] else None
        return {
            "eager_1x_cents": round(one_pass, 1),
            "eager_3x_cents": round(one_pass * 3, 1),
            "corpus_min": round(corpus_min, 1),
            "questions_cents": t["questions_cents"],
            "retina_cents": t["retina_cents"],
            "total_cash_cents": round(t["questions_cents"] + t["retina_cents"], 1),
            # marginal = the AVERAGE question vs re-watching everything once
            "avg_question_cents": round(avg_q, 1) if avg_q else None,
            "marginal_multiple": (round(one_pass / avg_q, 1) if avg_q else None),
        }

    def graph_snapshot(self, max_obs: int = 90) -> dict:
        """The memo graph, shaped for live visualization."""
        videos = self.run(
            "MATCH (v:Video) WHERE v.fovea = true RETURN v.id AS id, v.title AS title")
        questions = self.run(
            "MATCH (q:Q) WHERE q.text IS NOT NULL "
            "RETURN q.id AS id, q.text AS text, q.confidence AS confidence, "
            "q.spent_cents AS spent_cents, q.at AS at ORDER BY q.at")
        obs = self.run(
            "MATCH (o:Obs) OPTIONAL MATCH (o)-[:OF]->(v:Video) "
            "RETURN o.id AS id, o.kind AS kind, o.state AS state, o.cents AS cents, "
            "o.text AS text, o.start_s AS start_s, o.end_s AS end_s, "
            "o.question_id AS qid, v.id AS video_id "
            "ORDER BY o.at DESC LIMIT $n", n=max_obs)
        confirms = self.run(
            "MATCH (a:Obs)-[r:CONFIRMS|CONTRADICTS]->(b:Obs) "
            "RETURN a.id AS a, b.id AS b, type(r) AS kind")
        reused = self.run(
            "MATCH (q:Q)-[:REUSED]->(o:Obs) RETURN q.id AS q, o.id AS o")
        return {"videos": videos, "questions": questions, "obs": obs,
                "confirms": confirms, "reused": reused}

    def reset_learning(self) -> None:
        """Forget everything learned; keep the indexed videos (paid infrastructure)."""
        self.run("MATCH (o:Obs) DETACH DELETE o")
        self.run("MATCH (q:Q) DETACH DELETE q")
        self.run("MATCH (e:Ent) DETACH DELETE e")

    def reset(self) -> None:
        self.reset_learning()
        self.run("MATCH (v:Video) WHERE v.fovea = true DETACH DELETE v")


def _bucket_index(t: float, duration: float, buckets: int) -> int:
    return max(0, min(buckets - 1, int(t / (duration / buckets)))) if duration else 0


_default: MemoGraph | None = None


def get_memo() -> MemoGraph:
    global _default
    if _default is None:
        _default = MemoGraph()
        _default.ensure_schema()
    return _default
