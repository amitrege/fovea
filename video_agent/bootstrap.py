"""One-time setup: create a TwelveLabs index (+ Jockey knowledge store if available).

    uv run python -m video_agent.bootstrap

Prints the IDs to paste into .env.
"""

import sys

from twelvelabs import TwelveLabs

from .config import cfg

INDEX_NAME = "video-agent-demo"
STORE_NAME = "video-agent-demo-store"


def main() -> int:
    if not cfg.tl_api_key:
        print("TWELVELABS_API_KEY not set. Add it to .env first.")
        return 1

    with TwelveLabs(api_key=cfg.tl_api_key) as client:
        existing = [
            ix for ix in client.indexes.list()
            if getattr(ix, "index_name", None) == INDEX_NAME
        ]
        if existing:
            index_id = existing[0].id
            print(f"Reusing existing index {INDEX_NAME!r}")
        else:
            index = client.indexes.create(
                index_name=INDEX_NAME,
                models=[
                    # Marengo powers search; Pegasus powers analyze-by-video_id.
                    # NB: only marengo3.0 / pegasus1.2 are valid *index* models.
                    # Pegasus 1.5 is direct-input only (URL/asset, no indexing).
                    {"model_name": "marengo3.0", "model_options": ["visual", "audio"]},
                    {"model_name": "pegasus1.2", "model_options": ["visual", "audio"]},
                ],
            )
            index_id = index.id
            print(f"Created index {INDEX_NAME!r}")
        print(f"  TWELVELABS_INDEX_ID={index_id}")

        # Jockey is a research preview — absence is expected, not an error.
        try:
            stores = [
                s for s in client.knowledge_stores.list()
                if getattr(s, "name", None) == STORE_NAME
            ]
            if stores:
                store_id = stores[0].id
                print(f"Reusing existing knowledge store {STORE_NAME!r}")
            else:
                store = client.knowledge_stores.create(name=STORE_NAME)
                store_id = store.id
                print(f"Created knowledge store {STORE_NAME!r}")
            print(f"  TWELVELABS_KNOWLEDGE_STORE_ID={store_id}")
        except Exception as e:
            print(f"Skipped knowledge store — Jockey not enabled on this account ({type(e).__name__})")

    print("\nPaste the ID line(s) above into .env")
    return 0


if __name__ == "__main__":
    sys.exit(main())
