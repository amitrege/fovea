"""The demo agent: video perception (TwelveLabs) + graph memory (Neo4j).

    uv run python -m video_agent.agent "what videos do we have about X?"
"""

import sys

from strands import Agent

from .config import build_model
from .graph_tools import NEO4J_TOOLS
from .tl_tools import TWELVELABS_TOOLS

SYSTEM_PROMPT = """You are a video intelligence analyst.

You have two capabilities:

1. VIDEO PERCEPTION (TwelveLabs)
   - search_video: find moments across the library by meaning. Returns clips
     with video_id and start/end timestamps.
   - analyze_video: ask a question about one specific video or clip.
   - ask_video_corpus: corpus-level questions with cited moments (if enabled).

2. GRAPH MEMORY (Neo4j)
   - graph_schema: inspect the graph before querying. ALWAYS call this first.
   - query_graph: read-only Cypher.
   - write_graph: persist entities and relationships you discover.

Typical workflow: search_video to find candidate moments → analyze_video to
extract structured detail → write_graph to persist entities and their links →
query_graph to answer questions that span videos.

Prefer the graph for questions about relationships across videos; prefer
search_video for "where does X happen". Always ground claims in a video_id and
a timestamp. If a tool errors, report the error rather than guessing.
"""


def build_agent() -> Agent:
    return Agent(
        model=build_model(),
        system_prompt=SYSTEM_PROMPT,
        tools=[*TWELVELABS_TOOLS, *NEO4J_TOOLS],
    )


def main() -> int:
    agent = build_agent()
    if len(sys.argv) > 1:
        agent(" ".join(sys.argv[1:]))
        return 0

    print("Video agent ready. Ctrl-C to exit.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q:
            agent(q)
            print()


if __name__ == "__main__":
    sys.exit(main())
