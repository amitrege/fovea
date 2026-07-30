"""The anytime engine: runs one question through the saccade loop.

Recall is free and happens before the agent wakes. The agent then spends its
budget. Everything is emitted as events; the answer improves monotonically in
public.
"""

import asyncio
import uuid

from .config import cfg
from .events import EventBus
from .ledger import CostMeter, SessionGuard
from .memo import MemoGraph
from .planner import RunCtx, build_agent, mmss


class Engine:
    def __init__(self, memo: MemoGraph, perception, bus: EventBus | None = None,
                 guard: SessionGuard | None = None):
        self.memo = memo
        self.perception = perception
        self.bus = bus or EventBus()
        self.guard = guard or SessionGuard(cfg.session_cap_cents)

    def _recall_digest(self, question: str, question_id: str, meter: CostMeter,
                       use_recall: bool, run: str) -> tuple[str, list[dict]]:
        if not use_recall:
            return "(memory disabled for this run — cold start)", []
        emb = None
        if meter.can_afford(cfg.prices.embed_call):
            emb = self.perception.embed_text(question)
            if emb is not None:
                meter.charge("embed", cfg.prices.embed_call, "question embed", estimated=True)
                try:
                    self.memo.ensure_vector_index(len(emb))
                except Exception:
                    pass
        hits = self.memo.recall(question, embedding=emb)
        if not hits:
            return "(nothing relevant in memory yet — this corpus region is unexplored)", []
        saved = self.memo.mark_reused(question_id, [h["id"] for h in hits])
        self.bus.emit("recall", run, {"query": question, "hits": hits, "saved_cents": saved},
                      meter.spent_cents)
        lines = [f"{len(hits)} prior observation(s), already paid for (~{saved:.1f}¢ of past perception, free now):"]
        for h in hits:
            span = (f"{mmss(h.get('start_s'))}-{mmss(h.get('end_s'))}"
                    if h.get("start_s") is not None else "corpus-wide")
            lines.append(f"- [{h['id']}|{h['state']}] {h.get('video_id') or '?'} @ {span}: {h['text'][:200]}")
        return "\n".join(lines), hits

    async def ask(self, question: str, budget_cents: float | None = None,
                  use_recall: bool = True, run: str | None = None) -> dict:
        run = run or "run_" + uuid.uuid4().hex[:6]
        question_id = "q_" + uuid.uuid4().hex[:10]
        requested = budget_cents if budget_cents is not None else cfg.default_budget_cents
        session_left = max(0.0, self.guard.cap_cents - self.guard.spent_cents)
        effective = min(requested, session_left)
        meter = CostMeter(budget_cents=effective, guard=self.guard)

        try:
            roster = self.memo.videos()
            coverage = {v["id"]: self.memo.coverage(v["id"]) for v in roster}
        except Exception as e:
            self.bus.emit("error", run, {"where": "memo_graph",
                                         "error": f"{type(e).__name__}: {e}"[:200]})
            return {"run": run, "question_id": question_id, "question": question,
                    "answer": f"Memo graph unavailable: {e}", "confidence": 0.0,
                    "citations": [], "unresolved": [], "stop_reason": "infrastructure_error",
                    "integrity": {}, "spent_cents": 0.0, "curve": [],
                    "receipt": meter.receipt(), "session": {}, "recall_hits": 0,
                    "coverage": {}}
        self.bus.emit("ask_start", run, {
            "question": question, "question_id": question_id,
            "budget_cents": effective, "requested_cents": requested,
            "clamped": effective < requested, "use_recall": use_recall,
            "roster": roster, "coverage": coverage,
        })

        ctx = RunCtx(run=run, question_id=question_id, question=question,
                     meter=meter, memo=self.memo, perception=self.perception,
                     bus=self.bus, roster=roster, use_recall=use_recall)

        digest, recall_hits = self._recall_digest(question, question_id, meter, use_recall, run)
        # Digest-recalled observations are citable evidence this run — without
        # this, legitimate citations get branded "fabricated" at finalize.
        ctx.reused_obs.update(h["id"] for h in recall_hits)
        n_hits = len(recall_hits)
        task = (
            f"QUESTION: {question}\n\n"
            f"BUDGET: {effective:.0f}¢ for this question. Confidence target {cfg.confidence_target}.\n\n"
            f"MEMORY (free — perception previous questions paid for):\n{digest}\n\n"
            "Start with a provisional revise_belief based only on memory and priors. "
            "Then spend only on what the question still needs. Finalize when the next "
            "cent stops earning confidence."
        )

        agent = build_agent(ctx)
        text_buf = ""
        try:
            async for ev in agent.stream_async(task):
                if isinstance(ev, dict) and isinstance(ev.get("data"), str):
                    text_buf += ev["data"]
                    if len(text_buf) >= 240:
                        self.bus.emit("agent_text", run, {"text": text_buf}, meter.spent_cents)
                        text_buf = ""
        except Exception as e:
            self.bus.emit("error", run, {"where": "agent_loop", "error": f"{type(e).__name__}: {e}"[:300]},
                          meter.spent_cents)
        if text_buf:
            self.bus.emit("agent_text", run, {"text": text_buf}, meter.spent_cents)

        # The LLM loop is a real cost — meter it too (EST rates, shown on receipt).
        llm = {"tokens_in": 0, "tokens_out": 0, "cents_est": 0.0}
        try:
            usage = agent.event_loop_metrics.accumulated_usage
            llm = {"tokens_in": int(usage.get("inputTokens", 0)),
                   "tokens_out": int(usage.get("outputTokens", 0))}
            llm["cents_est"] = cfg.prices.llm_cents(llm["tokens_in"], llm["tokens_out"])
        except Exception:
            pass

        if ctx.finalized is None:
            last = ctx.curve[-1] if ctx.curve else None
            stop = ("budget_exhausted" if meter.remaining_cents < min(
                cfg.prices.search_call, cfg.prices.saccade_cents(cfg.saccade_min_s))
                else "model_stopped")
            ctx.finalized = {
                "answer": (last or {}).get("answer", "No answer reached."),
                "confidence": (last or {}).get("confidence", 0.3),
                "citations": [], "unresolved": ["run ended without finalize"],
                "stop_reason": stop,
                "integrity": {"citations_checked": 0, "citations_valid": 0,
                              "citations_bogus": [], "has_verified_support": False,
                              "unverified_high_confidence": False},
                "spent_cents": meter.spent_cents,
            }
            self.bus.emit("final", run, ctx.finalized, meter.spent_cents)

        self.memo.record_question(
            question_id, run, question, effective, meter.spent_cents,
            ctx.finalized["confidence"], ctx.finalized["answer"],
            ctx.finalized["stop_reason"])

        receipt = meter.receipt()
        receipt["llm"] = llm
        totals = self.memo.session_totals()
        result = {
            "run": run, "question_id": question_id, "question": question,
            **ctx.finalized, "curve": ctx.curve, "receipt": receipt,
            "session": totals, "recall_hits": n_hits,
            "coverage": {v["id"]: self.memo.coverage(v["id"]) for v in roster},
        }
        self.bus.emit("receipt", run, {"receipt": receipt, "session": totals,
                                       "counterfactual": self.memo.eager_counterfactual()},
                      meter.spent_cents)
        return result

    async def compare(self, question: str, budgets: tuple[float, float] = (3.0, 30.0)) -> dict:
        """Same question, two budgets, memory disabled for both. The knob, visible."""
        tag = uuid.uuid4().hex[:4]
        self.bus.emit("compare_start", f"cmp_{tag}", {"question": question, "budgets": list(budgets)})
        a = await self.ask(question, budgets[0], use_recall=False, run=f"cmpA_{tag}")
        b = await self.ask(question, budgets[1], use_recall=False, run=f"cmpB_{tag}")
        out = {"question": question, "runs": [a, b]}
        self.bus.emit("compare_done", f"cmp_{tag}", {
            "budgets": list(budgets),
            "confidences": [a["confidence"], b["confidence"]],
            "spent": [a["spent_cents"], b["spent_cents"]],
        })
        return out

    def ask_sync(self, *args, **kwargs) -> dict:
        return asyncio.run(self.ask(*args, **kwargs))
