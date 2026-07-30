"""The saccade planner: a Strands agent whose tools are priced perception.

The agent IS the loop. Free cognition (recall, revise_belief, finalize) plus
priced perception (glance, saccade, verify_fact). Budget discipline is enforced
in code; the prompt teaches value-of-information behavior on top.
"""

import time
from dataclasses import dataclass, field
from typing import Any

from strands import Agent, tool
from strands.tools.executors import SequentialToolExecutor

RUBRIC = (0.3, 0.5, 0.7, 0.85, 0.95)


def snap_confidence(c: float) -> float:
    """The rubric is ordinal; arbitrary floats are confidence theater."""
    return min(RUBRIC, key=lambda r: abs(r - float(c)))

from .config import build_model, cfg
from .events import EventBus
from .ledger import BudgetExceeded, CostMeter, SessionCapExceeded
from .memo import MemoGraph
from .perception import Perception, PerceptionError


def mmss(s: float | None) -> str:
    if s is None:
        return "?"
    s = int(s)
    return f"{s // 60:02d}:{s % 60:02d}"


@dataclass
class RunCtx:
    run: str
    question_id: str
    question: str
    meter: CostMeter
    memo: MemoGraph
    perception: Perception
    bus: EventBus
    roster: list[dict]  # fovea Video rows
    curve: list[dict] = field(default_factory=list)
    finalized: dict | None = None
    created_obs: set = field(default_factory=set)
    reused_obs: set = field(default_factory=set)
    tool_calls: int = 0
    saccade_spans: list[tuple] = field(default_factory=list)  # (video_id, start, end)
    verify_counts: dict = field(default_factory=dict)         # obs_id → count (cap 2/run)
    use_recall: bool = True                                   # False in A/B compare arms

    def video_by_id(self, vid: str) -> dict | None:
        for v in self.roster:
            if v["id"] == vid:
                return v
        return None

    def video_by_tl(self, tl_id: str) -> dict | None:
        for v in self.roster:
            if v.get("tl_video_id") == tl_id:
                return v
        return None


SYSTEM_PROMPT_TEMPLATE = """You are FOVEA, an anytime video-intelligence agent. \
Perception is a priced oracle: you pay cents to look, and your job is to answer \
questions about a video corpus for the fewest cents that reach the confidence \
target. Cheap wide perception is a "glance" (Marengo semantic search over the \
whole corpus). Expensive close perception is a "saccade" (Pegasus watches one \
short clip and answers a question about it).

THE CORPUS
{roster}

OPERATING RULES
1. Free moves first. Consult recalled memory (given in the task, or via \
recall_memory). Then call revise_belief with a PROVISIONAL answer and honest \
confidence BEFORE spending anything.
2. Glance before you saccade. Glances locate WHERE; saccades tell you WHAT.
3. Every priced call must name its value: in `rationale`, state the hypothesis \
this call will confirm or kill, and why this target beats the alternatives. If \
the best remaining move is worth less than it costs, stop and finalize.
4. Saccades are SHORT: 15-45 seconds, hard cap 60. Two tight saccades beat one \
long one — you learn where the signal is between them. Never re-saccade a span \
you already observed (inhibition of return) unless verifying a contested fact.
5. Confidence rubric — use these levels, not invented precision:
   0.30 prior/guess · 0.50 one weak signal · 0.70 one strong observation \
consistent with periphery · 0.85 two independent routes agree · 0.95 verified, \
no contradictions.
6. Call revise_belief after EVERY observation — it is how the audience sees \
your mind change. Confidence may go DOWN; that is honest and good.
7. Before finalizing at confidence ≥ 0.85, verify_fact the load-bearing \
observation via the second route (Marengo confirming Pegasus) if budget allows. \
Use expect="supports" with a claim that RESTATES the observation, or \
expect="refutes" with a rival hypothesis. If the result is CONTESTED, say so \
and revisit rather than average.
8. Distinguish SEEN (visual), HEARD (audio), and INFERRED. Cite every claim as \
video @ mm:ss-mm:ss with the obs_id. Never claim beyond your citations.
9. Budget lines appear in every tool result. NEVER plan a call you cannot \
afford; when remaining budget is below the cheapest useful move, finalize with \
your best answer and name what you would have looked at next.
10. Finish by calling finalize. Keep the final answer tight: verdict first, \
then the evidence trail.

Confidence target for this session: {target}. You are being watched live — \
your rationales are the show. Make them specific and short."""


def build_tools(ctx: RunCtx) -> list:
    prices = cfg.prices

    def _tick() -> str | None:
        ctx.tool_calls += 1
        if ctx.tool_calls > cfg.max_tool_calls:
            return "TOOL LIMIT REACHED — call finalize with your current best answer now."
        return None

    def _bl() -> str:
        return ctx.meter.budget_line()

    @tool
    def recall_memory(query: str) -> str:
        """Search the memo graph (free) for observations previous questions already paid for.

        Args:
            query: What you want to know, phrased as content, e.g. "bird attacks rabbit".
        """
        if (lim := _tick()):
            return lim
        if not ctx.use_recall:
            return ("Memory is DISABLED for this comparison run (cold start by design) — "
                    "both A/B arms must buy their own perception. " + _bl())
        emb = None
        if ctx.meter.can_afford(prices.embed_call):
            emb = ctx.perception.embed_text(query)
            if emb is not None:
                ctx.meter.charge("embed", prices.embed_call, f"recall embed: {query[:40]}", estimated=True)
        hits = ctx.memo.recall(query, embedding=emb)
        if not hits:
            return f"Memory has nothing on this yet. {_bl()}"
        ctx.reused_obs.update(h["id"] for h in hits)
        saved = ctx.memo.mark_reused(ctx.question_id, [h["id"] for h in hits])
        ctx.bus.emit("recall", ctx.run, {"query": query, "hits": hits, "saved_cents": saved},
                     ctx.meter.spent_cents)
        lines = [f"{len(hits)} memo hit(s) (reusing ~{saved:.1f}¢ of past perception):"]
        for h in hits:
            span = f"{mmss(h.get('start_s'))}-{mmss(h.get('end_s'))}" if h.get("start_s") is not None else "corpus"
            lines.append(f"- [{h['id']}|{h['state']}] {h.get('video_id') or '?'} @ {span}: {h['text'][:160]}")
        return "\n".join(lines) + f"\n{_bl()}"

    @tool
    def glance(query: str, rationale: str) -> str:
        """Cheap peripheral vision: semantic search across the WHOLE corpus (Marengo).
        Returns ranked moments (video + timespan). Use to locate where to saccade.

        Args:
            query: Content to find, e.g. "squirrel throws fruit".
            rationale: The hypothesis this glance tests and why it is the best next cent.
        """
        if (lim := _tick()):
            return lim
        if not ctx.meter.can_afford(prices.search_call):
            return f"BUDGET REFUSED: glance costs ~{prices.search_call:.1f}¢. {_bl()} Finalize instead."
        entry = ctx.meter.charge("glance", prices.search_call, f"search: {query[:60]}", estimated=True)
        ctx.bus.emit("glance_start", ctx.run, {"query": query, "rationale": rationale,
                                               "price_cents": prices.search_call}, ctx.meter.spent_cents)
        try:
            hits = ctx.perception.glance(query, cfg.retina_index_id)
        except Exception as e:
            ctx.meter.refund(entry)
            ctx.bus.emit("error", ctx.run, {"tool": "glance", "error": str(e)[:200]}, ctx.meter.spent_cents)
            return f"Glance failed: {type(e).__name__}: {str(e)[:160]}. Not charged. {_bl()}"
        shown = []
        for h in hits:
            v = ctx.video_by_tl(h["tl_video_id"])
            name = v["id"] if v else h["tl_video_id"][:8]
            t = f" | heard: \"{h['transcription'][:80]}\"" if h.get("transcription") else ""
            shown.append(f"- {name} @ {mmss(h['start_s'])}-{mmss(h['end_s'])} (rank {h['rank']}){t}")
        text = f"glance \"{query}\" → " + (f"{len(hits)} hit(s):\n" + "\n".join(shown) if hits else "no hits")
        obs_id = ctx.memo.record_obs(ctx.question_id, ctx.run, None, "glance", text,
                                     prices.search_call, model="marengo3.0")
        ctx.created_obs.add(obs_id)
        ctx.bus.emit("glance_result", ctx.run, {"query": query, "hits": hits, "obs_id": obs_id},
                     ctx.meter.spent_cents)
        return f"[{obs_id}] {text}\n{_bl()}"

    @tool
    def saccade(video_id: str, start_s: float, end_s: float, question: str,
                rationale: str, entities: list[str] | None = None) -> str:
        """Expensive foveal vision: Pegasus watches ONE clip closely and answers a question.
        Cost is 2.1¢ per minute of clip. Keep clips 10-60s and questions extractive.

        Args:
            video_id: Corpus video id (from THE CORPUS list or a glance result).
            start_s: Clip start in seconds.
            end_s: Clip end in seconds.
            question: What to extract from this clip, specific and answerable.
            rationale: The hypothesis this saccade confirms or kills; why this span.
            entities: Optional names of things you expect (for the memo graph).
        """
        if (lim := _tick()):
            return lim
        v = ctx.video_by_id(video_id) or ctx.video_by_tl(video_id)
        if not v:
            return f"Unknown video_id {video_id!r}. Known: {[r['id'] for r in ctx.roster]}. {_bl()}"
        # Clamp into [0, duration] — the API 400s on end_time > duration, which
        # would waste a turn exactly when the model probes a video's ending.
        dur = v.get("duration_s") or 0
        start_s, end_s = max(0.0, float(start_s)), float(end_s)
        if dur:
            start_s = min(start_s, max(0.0, dur - cfg.saccade_min_s))
            end_s = min(end_s, dur)
        if end_s - start_s < cfg.saccade_min_s:
            end_s = start_s + cfg.saccade_min_s
            if dur and end_s > dur:
                end_s, start_s = dur, max(0.0, dur - cfg.saccade_min_s)
        if end_s - start_s > cfg.saccade_max_s:
            end_s = start_s + cfg.saccade_max_s
        for (pvid, ps, pe) in ctx.saccade_spans:
            if pvid == v["id"] and start_s < pe and end_s > ps:
                overlap = min(end_s, pe) - max(start_s, ps)
                if overlap > 0.5 * (end_s - start_s):
                    # exception: a contested observation on this span MAY be re-watched
                    contested_here = any(
                        o.get("state") == "contested"
                        for o in ctx.memo.overlapping_obs(v["id"], start_s, end_s)
                    )
                    if not contested_here:
                        return (f"INHIBITION OF RETURN: you already saccaded {v['id']} "
                                f"@ {mmss(ps)}-{mmss(pe)} this question. Use that observation, "
                                f"or pick a different span. {_bl()}")
        # cross-question economy: warn (not block) when re-buying owned footage
        owned = [o for o in ctx.memo.overlapping_obs(v["id"], start_s, end_s)
                 if o.get("kind") == "saccade" and o.get("state") != "contested"
                 and o["id"] not in ctx.created_obs]
        ownership_note = ""
        if owned:
            o = owned[0]
            ownership_note = (f"\nNOTE: span overlaps [{o['id']}] which a previous question "
                              f"already paid {o.get('cents', 0):.1f}¢ for — recall_memory gets "
                              f"it free. Proceeding re-buys the footage.")
        cost = prices.saccade_cents(end_s - start_s)
        if not ctx.meter.can_afford(cost):
            return (f"BUDGET REFUSED: this {end_s - start_s:.0f}s saccade costs {cost:.1f}¢ "
                    f"but only {ctx.meter.remaining_cents:.1f}¢ remains. Shorten the clip "
                    f"or finalize. {_bl()}")
        entry = ctx.meter.charge("saccade", cost, f"{v['id']} {mmss(start_s)}-{mmss(end_s)}: {question[:50]}")
        ctx.bus.emit("saccade_start", ctx.run,
                     {"video_id": v["id"], "start_s": start_s, "end_s": end_s,
                      "question": question, "rationale": rationale, "price_cents": cost},
                     ctx.meter.spent_cents)
        try:
            answer = ctx.perception.saccade(v, start_s, end_s, question)
        except Exception as e:
            ctx.meter.refund(entry)
            ctx.bus.emit("error", ctx.run, {"tool": "saccade", "error": str(e)[:200]}, ctx.meter.spent_cents)
            return f"Saccade failed: {type(e).__name__}: {str(e)[:160]}. Not charged. {_bl()}"
        emb = None
        if ctx.meter.can_afford(prices.embed_call):
            emb = ctx.perception.embed_text(answer[:400])
            if emb is not None:
                ctx.meter.charge("embed", prices.embed_call, "obs embed", estimated=True)
        obs_id = ctx.memo.record_obs(
            ctx.question_id, ctx.run, v["id"], "saccade", answer, cost,
            start_s=start_s, end_s=end_s, prompt=question, model="pegasus1.5",
            entities=entities, embedding=emb,
        )
        ctx.created_obs.add(obs_id)
        ctx.saccade_spans.append((v["id"], start_s, end_s))
        ctx.bus.emit("saccade_result", ctx.run,
                     {"obs_id": obs_id, "video_id": v["id"], "start_s": start_s,
                      "end_s": end_s, "text": answer[:500], "cents": cost},
                     ctx.meter.spent_cents)
        return (f"[{obs_id}] SEEN in {v['id']} @ {mmss(start_s)}-{mmss(end_s)}:\n{answer}"
                f"{ownership_note}\n{_bl()}")

    @tool
    def verify_fact(obs_id: str, claim_query: str, rationale: str,
                    expect: str = "supports") -> str:
        """Second-route check: ask Marengo (a DIFFERENT model) whether it independently
        finds `claim_query` near where the observation was made.

        Direction matters. With expect="supports", claim_query RESTATES the observation
        (found → verified, absent → contested). With expect="refutes", claim_query is a
        RIVAL hypothesis (found → the observation becomes contested, absent → it survives).

        Args:
            obs_id: The observation under test (e.g. obs_ab12cd34ef).
            claim_query: Search-phrased claim, e.g. "bird drops apple on squirrel".
            rationale: Why this fact is load-bearing enough to spend a verification on.
            expect: "supports" if claim restates the observation, "refutes" if it rivals it.
        """
        if (lim := _tick()):
            return lim
        obs = ctx.memo.get_obs(obs_id)
        if not obs or obs.get("start_s") is None or not obs.get("video_id"):
            return f"Cannot verify {obs_id}: no such spanned observation. {_bl()}"
        v = ctx.video_by_id(obs["video_id"])
        if not v or not v.get("tl_video_id"):
            return f"Cannot verify {obs_id}: video not in retina index. {_bl()}"
        if ctx.verify_counts.get(obs_id, 0) >= 2:
            return (f"VERIFY CAP: {obs_id} has been checked twice this run. Re-rolling "
                    f"verification until it agrees is not evidence. {_bl()}")
        if not ctx.meter.can_afford(prices.search_call):
            return f"BUDGET REFUSED: verify costs ~{prices.search_call:.1f}¢. {_bl()}"
        entry = ctx.meter.charge("verify", prices.search_call,
                                 f"verify {obs_id}: {claim_query[:50]}", estimated=True)
        ctx.bus.emit("verify_start", ctx.run,
                     {"obs_id": obs_id, "claim": claim_query, "rationale": rationale,
                      "price_cents": prices.search_call}, ctx.meter.spent_cents)
        try:
            agree, hits = ctx.perception.verify(
                claim_query, v["tl_video_id"], cfg.retina_index_id,
                obs["start_s"], obs["end_s"] or obs["start_s"])
        except Exception as e:
            ctx.meter.refund(entry)
            ctx.bus.emit("error", ctx.run, {"tool": "verify", "error": str(e)[:200]}, ctx.meter.spent_cents)
            return f"Verify failed: {type(e).__name__}: {str(e)[:160]}. Not charged. {_bl()}"
        # count only verifies that actually ran (failures were refunded above)
        ctx.verify_counts[obs_id] = ctx.verify_counts.get(obs_id, 0) + 1
        supports = expect != "refutes"
        # Evidence direction:
        #   supports + found   → CONFIRMS edge (positive evidence)
        #   supports + absent  → CONTRADICTS edge (the restatement isn't there)
        #   refutes  + found   → CONTRADICTS edge (rival independently found)
        #   refutes  + absent  → NO edge, NO upgrade — absence of a rival is not
        #                        positive evidence (else strawmen mint VERIFIED).
        if supports:
            edge = "CONFIRMS" if agree else "CONTRADICTS"
        else:
            edge = "CONTRADICTS" if agree else None
        vtext = (f"Marengo {'FINDS' if agree else 'DOES NOT FIND'} "
                 f"{'(supporting)' if supports else '(rival)'} \"{claim_query}\" "
                 f"near {mmss(obs['start_s'])}-{mmss(obs['end_s'])}")
        v_obs = ctx.memo.record_obs(ctx.question_id, ctx.run, obs["video_id"], "verify",
                                    vtext, prices.search_call, start_s=obs["start_s"],
                                    end_s=obs["end_s"], model="marengo3.0")
        ctx.created_obs.add(v_obs)
        if edge:
            ctx.memo.link(v_obs, edge, obs_id)
        # State is DERIVED from accumulated evidence, not last-write-wins:
        # any contradiction pins `contested` until confirms exceed by 2.
        state = ctx.memo.derive_state(obs_id)
        counts = ctx.memo.link_counts(obs_id)
        ctx.bus.emit("verify_result", ctx.run,
                     {"obs_id": obs_id, "verify_obs_id": v_obs, "agree": state == "verified",
                      "found": agree, "expect": expect, "counts": counts,
                      "state": state, "claim": claim_query}, ctx.meter.spent_cents)
        if state == "verified":
            outcome = "VERIFIED — two independent models agree."
        elif state == "contested":
            outcome = (f"CONTESTED ({counts['confirms']} support / {counts['contradicts']} "
                       "contradict). Trust it less; revisit or finalize with the "
                       "disagreement disclosed.")
        else:
            outcome = ("UNCHANGED — the rival was not found, which is weak evidence; "
                       "the observation survives but is not upgraded.")
        return f"[{v_obs}] {outcome} {_bl()}"

    @tool
    def revise_belief(answer: str, confidence: float, note: str) -> str:
        """Update your working answer and confidence. Call after EVERY observation,
        and once at the start with your provisional (pre-spend) answer.

        Args:
            answer: Current best answer, one or two sentences.
            confidence: Rubric level: 0.3, 0.5, 0.7, 0.85, or 0.95.
            note: One line on what just changed your mind (or "prior" for the first call).
        """
        if (lim := _tick()):
            return lim
        snapped = snap_confidence(confidence)
        point = {"spent_cents": ctx.meter.spent_cents, "confidence": snapped,
                 "answer": answer, "note": note, "t": time.time()}
        ctx.curve.append(point)
        ctx.bus.emit("belief", ctx.run, point, ctx.meter.spent_cents)
        return f"Belief recorded ({snapped:.2f} @ {ctx.meter.spent_cents:.1f}¢ spent). {_bl()}"

    @tool(context=True)
    def finalize(answer: str, confidence: float, citations: list[dict],
                 unresolved: list[str] | None = None, stop_reason: str = "confident",
                 tool_context: Any = None) -> str:
        """Commit the final answer. Call exactly once, at the end.

        Args:
            answer: Final answer in markdown. Verdict first, evidence after.
            confidence: Final rubric confidence.
            citations: One dict per claim: {"obs_id": "...", "claim": "..."} — obs_ids
                must be observations from this run or recalled memory.
            unresolved: Open questions or contested facts you could not settle.
            stop_reason: One of: confident | budget_exhausted | diminishing_returns | tool_limit.
        """
        if ctx.finalized is not None:
            return ("Already finalized. The first final answer stands — "
                    "re-finalizing cannot wash a flagged citation ledger. Stop now.")
        confidence = snap_confidence(confidence)
        valid, bogus, pointers, reused_cited = [], [], 0, 0.0
        for c in citations or []:
            oid = str(c.get("obs_id", ""))
            # Only observations THIS run created or explicitly recalled count —
            # citing un-recalled graph nodes would be uninspected evidence.
            if oid in ctx.created_obs or oid in ctx.reused_obs:
                obs = ctx.memo.get_obs(oid)
                if obs:  # enrich for the UI: chips can replay the cited span
                    c = {**c, "video_id": obs.get("video_id"),
                         "start_s": obs.get("start_s"), "end_s": obs.get("end_s"),
                         "state": obs.get("state"), "kind": obs.get("kind")}
                    if obs.get("kind") == "glance":
                        pointers += 1  # a glance locates; it does not attest content
                    if oid in ctx.reused_obs:
                        reused_cited += obs.get("cents") or 0.0
                valid.append(c)
            else:
                bogus.append(oid)
        cited_states = [c.get("state") for c in valid]
        integrity = {
            "citations_checked": len(citations or []),
            "citations_valid": len(valid),
            "citations_bogus": bogus,
            "pointer_citations": pointers,
            "has_verified_support": "verified" in cited_states,
            "unverified_high_confidence": confidence >= 0.85 and "verified" not in cited_states,
        }
        ctx.finalized = {
            "answer": answer, "confidence": confidence, "citations": valid,
            "unresolved": unresolved or [], "stop_reason": stop_reason,
            "integrity": integrity, "spent_cents": ctx.meter.spent_cents,
            "reused_cited_cents": round(reused_cited, 2),
        }
        ctx.bus.emit("final", ctx.run, ctx.finalized, ctx.meter.spent_cents)
        # Hard-stop the agent loop — a final answer ends the run, full stop.
        try:
            if tool_context is not None:
                tool_context.invocation_state.setdefault("request_state", {})[
                    "stop_event_loop"] = True
        except Exception:
            pass
        if bogus:
            return (f"Final answer recorded, but citations {bogus} do not exist in the "
                    f"ledger and were DROPPED. The audience sees this.")
        return "Final answer recorded with verified citation ledger. Stop now."

    return [recall_memory, glance, saccade, verify_fact, revise_belief, finalize]


def build_agent(ctx: RunCtx) -> Agent:
    roster_lines = []
    for v in ctx.roster:
        cov = ctx.memo.coverage(v["id"], buckets=24)
        roster_lines.append(
            f"- {v['id']}: \"{v['title']}\" — {mmss(v.get('duration_s'))} long; "
            f"foveated so far: {cov['pct']:.1f}% ({cov['foveated_s']:.0f}s)"
        )
    prompt = SYSTEM_PROMPT_TEMPLATE.format(
        roster="\n".join(roster_lines) or "- (empty corpus)",
        target=cfg.confidence_target,
    )
    return Agent(model=build_model(), system_prompt=prompt, tools=build_tools(ctx),
                 callback_handler=None,
                 # Sequential: parallel tool threads would race the budget meter,
                 # and the saccade log should read as one train of thought anyway.
                 tool_executor=SequentialToolExecutor())
