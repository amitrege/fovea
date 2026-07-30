"""Verify every credential and service. Run this the moment you have API keys.

    uv run python -m video_agent.check_setup
"""

import sys

from .config import cfg

OK, FAIL, SKIP = "\033[32m PASS \033[0m", "\033[31m FAIL \033[0m", "\033[33m SKIP \033[0m"


def check_neo4j() -> bool:
    try:
        from .graph_tools import run_cypher

        rows = run_cypher("RETURN 1 AS ok")
        assert rows and rows[0]["ok"] == 1
        ver = run_cypher(
            "CALL dbms.components() YIELD name, versions "
            "RETURN name, versions[0] AS v"
        )
        print(f"{OK} Neo4j  {cfg.neo4j_uri}  ({ver[0]['name']} {ver[0]['v']})")
        return True
    except Exception as e:
        print(f"{FAIL} Neo4j  {cfg.neo4j_uri}  {type(e).__name__}: {e}")
        print("       → local: docker start video-agent-neo4j")
        return False


def check_twelvelabs() -> bool:
    if not cfg.tl_api_key:
        print(f"{SKIP} TwelveLabs  TWELVELABS_API_KEY not set")
        return False
    try:
        from twelvelabs import TwelveLabs

        with TwelveLabs(api_key=cfg.tl_api_key) as client:
            indexes = list(client.indexes.list())
        print(f"{OK} TwelveLabs  key valid, {len(indexes)} index(es) visible")
        for ix in indexes[:5]:
            models = [getattr(m, "model_name", "?") for m in getattr(ix, "models", [])]
            print(f"       - {getattr(ix, 'id', '?')}  {getattr(ix, 'index_name', '?')}  {models}")
        if not cfg.tl_index_id:
            print("       → TWELVELABS_INDEX_ID unset: run `uv run python -m video_agent.bootstrap`")
        return True
    except Exception as e:
        print(f"{FAIL} TwelveLabs  {type(e).__name__}: {e}")
        return False


def check_jockey() -> bool:
    if not cfg.tl_api_key:
        print(f"{SKIP} Jockey  no TwelveLabs key")
        return False
    try:
        from twelvelabs import TwelveLabs

        with TwelveLabs(api_key=cfg.tl_api_key) as client:
            stores = list(client.knowledge_stores.list())
        print(f"{OK} Jockey  {len(stores)} knowledge store(s) — you have preview access")
        for s in stores[:5]:
            print(f"       - {getattr(s, 'id', '?')}  {getattr(s, 'name', '?')}")
        return True
    except Exception as e:
        print(f"{SKIP} Jockey  not available on this account ({type(e).__name__})")
        print("       → research preview; the demo works without it")
        return False


def check_model() -> bool:
    if cfg.model_provider == "anthropic" and not cfg.anthropic_api_key:
        print(f"{SKIP} Model  ANTHROPIC_API_KEY not set")
        return False
    try:
        from strands import Agent

        from .config import build_model

        agent = Agent(model=build_model(), tools=[])
        reply = agent("Reply with exactly: ready")
        print(f"{OK} Model  {cfg.model_provider}/{cfg.model_id}  → {str(reply).strip()[:40]!r}")
        return True
    except Exception as e:
        print(f"{FAIL} Model  {cfg.model_provider}/{cfg.model_id}  {type(e).__name__}: {e}")
        return False


def main() -> int:
    print("\n── video-agent-demo setup check ──\n")
    results = [check_neo4j(), check_twelvelabs(), check_jockey(), check_model()]
    print()
    # Jockey (index 2) is optional — don't fail the run on it.
    required = results[:2] + results[3:]
    if all(required):
        print("All required components ready.\n")
        return 0
    print("Some required components are not ready — see above.\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
