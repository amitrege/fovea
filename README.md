# FOVEA — test-time compute for video

> Everyone else builds a warehouse; we built a fovea.

Strands Agents + TwelveLabs + Neo4j. The eager pipeline (index everything,
describe everything, GraphRAG the result) is open-loop, economically
upside-down, and epistemically flat. FOVEA inverts it: video sits cold behind a
cheap Marengo search index (the **retina**); questions drive perception. The
agent **glances** (semantic search, ~0.5¢), **saccades** (Pegasus watches one
15-45s clip closely, 2.1¢/min), **verifies** (a *different* model must
independently find the claim), and **memoizes** every observation into Neo4j
with cost, provenance, and epistemic state (`glanced` / `verified` /
`contested`). Answers are *anytime*: provisional in seconds, confidence climbs
as cents are spent, and a hard budget is enforced in code. The graph is not an
archive of the video — it is the accumulated fovea of everyone's curiosity,
dense where questions landed, empty where nobody cared, and cheaper every time
you return.

Imported methods, none from the video literature: **active/foveated
perception** (robotics), **anytime algorithms** (classic AI), **memoization**
(programming languages), **value-of-information** planning (decision theory),
and cross-model agreement as **verification**.

## Run the demo

```bash
uv run python -m fovea seed          # one-time: download seed video, build retina (~42¢)
uv run python -m fovea serve         # http://localhost:8465
uv run python -m fovea ask "how does the conflict end?" --budget 12   # CLI mode
uv run python -m fovea receipt       # session totals + eager counterfactual
uv run python -m fovea reset --yes   # wipe the memo graph
```

Needs: local Neo4j (below), `TWELVELABS_API_KEY` in `.env`,
`ANTHROPIC_API_KEY` in the environment.

```bash
uv run pytest tests/                 # 34 tests, no metered calls (fakes + local Neo4j)
```

---

## Appendix: the starter agent (`video_agent/`)

The generic Strands + TwelveLabs + Neo4j starter this repo began with — kept as
the baseline foil.

## Status

| Component | State |
|---|---|
| Python deps | installed (`uv.lock`) |
| Neo4j 2025.10 | running locally in Docker, port 7687 / browser 7474 |
| TwelveLabs | waiting on API key |
| Model provider | waiting on `ANTHROPIC_API_KEY` (or AWS creds for Bedrock) |

## Setup

1. Put your keys in `.env` (already created from `.env.example`):

   - `TWELVELABS_API_KEY` — https://playground.twelvelabs.io
   - `ANTHROPIC_API_KEY` — https://console.anthropic.com
     (or set `MODEL_PROVIDER=bedrock` and use AWS creds)

2. Create the TwelveLabs index, then paste the printed IDs back into `.env`:

   ```bash
   uv run python -m video_agent.bootstrap
   ```

3. Verify everything:

   ```bash
   uv run python -m video_agent.check_setup
   ```

4. Run the agent:

   ```bash
   uv run python -m video_agent.agent "what's in the video library?"
   uv run python -m video_agent.agent          # interactive
   ```

## Neo4j

Already running. Browser at http://localhost:7474 — user `neo4j`, password
`devpassword`.

```bash
docker start video-agent-neo4j     # after a reboot
docker stop  video-agent-neo4j
colima start                       # if the Docker daemon is down
```

To use Neo4j Aura instead, swap `NEO4J_URI` / `NEO4J_PASSWORD` in `.env` for the
values in Aura's downloaded credentials file. Nothing else changes.

## Layout

```
video_agent/
  config.py       env loading + model provider selection
  tl_tools.py     search_video, analyze_video, ask_video_corpus
  graph_tools.py  graph_schema, query_graph, write_graph
  agent.py        assembles the Strands agent
  bootstrap.py    one-time TwelveLabs index / knowledge store creation
  check_setup.py  credential + service verification
```

## Known issues

**`strands_tools.search_video` / `chat_video` are broken against the current
TwelveLabs SDK.** `strands-agents-tools` 0.8.5 ships those tools written against
the TwelveLabs 0.4.x SDK, but the current SDK is 1.3.1. Verified failures:

- `search_video` calls `client.search.query(options=...)`; 1.3.x renamed it to
  `search_options=` → `TypeError`.
- `chat_video`'s upload path calls `client.task.create(...)`; 1.3.x has
  `client.tasks` (plural) and the arg is `video_file=`, not `file=` →
  `AttributeError`. Its `video_id` path still works.

So `video_agent/tl_tools.py` reimplements them against 1.3.1. Don't import the
stock ones. Pinning TwelveLabs back to 0.4.x would fix them but would cost you
Marengo 3.0, Pegasus 1.5, and Jockey (`knowledge_stores` / `responses`), which
only exist on 1.3.x.

**Jockey is a research preview.** `ask_video_corpus` and the knowledge-store half
of `bootstrap.py` degrade gracefully if your account lacks access — everything
else works without it.
