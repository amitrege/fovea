"""fovea CLI.

    uv run python -m fovea seed                 # one-time corpus setup
    uv run python -m fovea serve [--port 8465]  # the demo
    uv run python -m fovea ask "question" [--budget 12] [--no-recall]
    uv run python -m fovea receipt              # session totals
    uv run python -m fovea reset --yes          # wipe the memo graph
"""

import argparse
import asyncio
import sys


def main() -> int:
    ap = argparse.ArgumentParser(prog="fovea")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed")
    ig = sub.add_parser("ingest")
    ig.add_argument("source"); ig.add_argument("--id", dest="video_id", default=None)
    ig.add_argument("--title", default=None)
    sv = sub.add_parser("serve"); sv.add_argument("--port", type=int, default=8465)
    aq = sub.add_parser("ask")
    aq.add_argument("question"); aq.add_argument("--budget", type=float, default=None)
    aq.add_argument("--no-recall", action="store_true")
    sub.add_parser("receipt")
    rs = sub.add_parser("reset"); rs.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    if args.cmd == "seed":
        from .seed import main as seed_main
        return seed_main()

    if args.cmd == "ingest":
        from .ingest import ingest as run_ingest
        return run_ingest(args.source, args.video_id, args.title)

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("fovea.server:app", port=args.port, log_level="warning")
        return 0

    if args.cmd == "ask":
        from .engine import Engine
        from .events import EventBus
        from .memo import get_memo
        from .perception import RealPerception

        bus = EventBus()
        def printer(ev):
            p = ev.payload
            line = {
                "ask_start": lambda: f"▶ {p['question']!r} budget {p['budget_cents']}¢",
                "recall": lambda: f"↺ {len(p['hits'])} memo hit(s), ~{p['saved_cents']}¢ reused",
                "glance_start": lambda: f"◌ glance {p['query']!r} — {p['rationale']}",
                "saccade_start": lambda: (f"● saccade {p['video_id']} {p['start_s']:.0f}-{p['end_s']:.0f}s "
                                          f"({p['price_cents']:.1f}¢) — {p['rationale']}"),
                "saccade_result": lambda: f"  → {p['text'][:160]}",
                "verify_result": lambda: {
                    "verified": f"✓ VERIFIED {p['claim']!r}",
                    "contested": f"✗ CONTESTED {p['claim']!r}",
                }.get(p.get("state"), f"· UNCHANGED (weak evidence) {p['claim']!r}"),
                "belief": lambda: f"△ conf {p['confidence']:.2f} @ {p['spent_cents']:.1f}¢ — {p['note']}",
                "final": lambda: f"■ FINAL conf {p['confidence']:.2f} @ {p['spent_cents']:.1f}¢ ({p['stop_reason']})",
                "error": lambda: f"! {p}",
            }.get(ev.type)
            if line:
                print(line(), flush=True)
        bus.add_printer(printer)
        eng = Engine(memo=get_memo(), perception=RealPerception(), bus=bus)
        res = asyncio.run(eng.ask(args.question, args.budget, use_recall=not args.no_recall))
        print("\n" + "=" * 60)
        print(res["answer"])
        print(f"\nconfidence {res['confidence']:.2f} · spent {res['spent_cents']:.1f}¢ "
              f"· {res['stop_reason']}")
        return 0

    if args.cmd == "receipt":
        import json

        from .memo import get_memo
        m = get_memo()
        print(json.dumps({"session": m.session_totals(),
                          "counterfactual": m.eager_counterfactual()}, indent=2))
        return 0

    if args.cmd == "reset":
        if not args.yes:
            print("refusing without --yes"); return 1
        from .memo import get_memo
        get_memo().reset()
        print("memo graph wiped (videos, observations, questions, entities)")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
