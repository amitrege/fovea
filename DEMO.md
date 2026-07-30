# FOVEA — run of show

One idea, shown not explained: **perception is a priced oracle; questions decide
where it looks; the graph remembers what curiosity paid for.**

The live window holds exactly ONE question (a 12¢ run takes 60–120s). Everything
else is pre-staged warm state or a Q&A weapon.

---

## Pre-demo ritual (do this fresh, ~30 min before)

```bash
colima start && docker start video-agent-neo4j          # infra
uv run python -m fovea reset --yes                      # wipe the memo graph
uv run python -m fovea seed                             # restores video node (no re-ingest cost)
eval "$(grep -E '^\s*export ANTHROPIC_API_KEY' ~/.zshrc)"
uv run python -m fovea serve                            # leave running
```

Then run the **warm-up question** once, from the UI, at **8¢**:

> How does the rabbit end up in conflict with the other animals, and how does it end?

8¢ is deliberately too little — it reliably ends ~0.50 confidence,
`budget_exhausted`, with the ending under-resolved and (often) a CONTESTED
observation. **That stored doubt is your opening slide.** Leave the server up;
the page will replay it.

Rules:
- **Never rehearse the live question against the demo graph** — memory makes
  repeats cheap, which ruins the theater. Rehearse on scratch, then reset.
- Check the warm state: if no red CONTESTED notch exists, the script still
  works — "ran out of budget still unsure" is the doubt artifact.
- Set the browser to the demo display resolution BEFORE the session.

---

## The 90 seconds

**0:00–0:12 — cold open on the warm screen.** "Everyone else answers questions
about video by paying to watch all of it first. FOVEA watches nothing until you
ask. Earlier it spent eight cents on this film and ran out of budget still
unsure how the story ends — that doubt is stored, on the record." *Point at the
0.50.*

**0:12–0:20 — ask.** Type (live, rehearsed): **"Who bullies the rabbit, and
what does the rabbit do about it?"** Slider at 12¢. "Twelve cents, hard cap."
Enter.

**0:20–0:35 — recall + provisional.** The recall line lands ("X¢ of past
perception available free", possibly with a red CONTESTED count). Say: "First
move is free — it remembered what the last question already paid for,
including the part it doubted." Provisional belief plots at ~0¢. "Half-cent
glances find *where*. It still hasn't watched anything."

**0:35–0:55 — saccades.** The eye panel plays the clip it is paying to watch;
the map pulses; priced rationales scroll. Read exactly ONE rationale verbatim,
then: "It argues for every cent before spending it." **Then stop talking.**

**0:55–1:15 — the drop.** The last saccade lands on the finale span it recalled
as doubtful; the belief steps across the 0.85 target line; citations and the
ledger stamp appear. *Silence from the rationale until the step renders. Step
back from the laptop.* Then, slowly: "It just spent its last three cents
settling its own recorded doubt — nothing else. 0.85, cited to the second."

**1:15–1:30 — close.** Hover a dark stretch of the map, read the tooltip:
"unobserved — the fovea never needed to look here." Point at the receipt strip:
"Two questions, nineteen cents, five of them remembered. The full bill —
retina included — is on the screen, next to what watching everything would
cost. On a ten-minute film they're comparable. On a thousand hours, this line
is the product." Stop.

**Backup live question** (if judges want a fresh one, or if recall answers Q2
for free): *"What is the rabbit doing before the other animals show up?"* —
targets the cold open region. If memory answers it instantly for ~0¢, that IS
the pitch: "Memory just ate the demo — here's one it has never seen."

---

## Q&A weapons (do not volunteer; fire when asked)

**"What if I pay more?"** → click **A/B** with the slider at 30¢: same
question, 3¢ vs 30¢, memory off for both, two curves on one chart. Say the
sentence: *"You can buy accuracy."*

**"Ask it again."** → re-run the live question: near-instant, ~0¢, answered
from memory. "Watch it get cheaper as you ask."

**"What did it REALLY cost, including the LLM?"** → open the itemized receipt:
the `llm loop` line shows tokens and estimated cents next to the perception
lines. Nothing is hidden; per-call prices are marked `~` (estimates), per-minute
prices are published rates.

**"You paid 42¢ to index — isn't eager cheaper here?"** → "Correct, and the
receipt says so: at ten minutes of corpus, retina + questions ≈ one eager
pass. The retina is the common cost of ANY searchable system; the avoidable
cost is Pegasus-minutes, and that's what questions meter. The crossover is
corpus size: at 10 hours, eager 1-pass is ~$12.60 before anyone asks anything;
our marginal question stays 2–12¢ and touches a few percent of the timeline."

**"Is 0.85 a probability? Where's the calibration?"** → "No — it's an ordinal
evidence-state rubric, snapped in code: 0.85 is *defined* as two independent
routes agreeing. The auditable object is the citation ledger — every claim
resolves to a model, a timespan, and cents — plus a hard flag when confidence
≥0.85 rests on a single route. Click any citation: the clip replays."

**"Your verifier is just Marengo search agreeing — false positives?"** →
"Agreement is deliberately conservative: tight ±8s window, top-rank hits only,
absence of a rival never upgrades anything, one contradiction pins CONTESTED
until support outweighs it by two, and re-rolling verification is capped. And
disagreement genuinely fires — our first live run ended CONTESTED. Every
VERIFIED is a timestamped pointer you can check in the player, not an opaque
score."

**"VideoAgent / Deep Video Discovery / VideoRAG already do agentic video
search."** → "The loop isn't the contribution. The contribution is making
perception a *priced, audited, memoized* oracle: a hard budget enforced in
code with refunds, per-observation cost + provenance + epistemic state in a
graph that later questions inherit for free, cross-model contestation as a
first-class outcome, and a receipt. None of those systems account for a cent
or remember across questions."

**"Why not TwelveLabs' own Jockey?"** → "Jockey ingests eagerly into its
knowledge store — understanding at ingest time, economics hidden. FOVEA is
lazy, question-driven, and cost-metered, with the memory in an open Neo4j
graph you can audit in Cypher. We deliberately kept the unit economics on the
outside of the API."

**"What breaks?"** → "Ambiguous pronouns in glance queries, saccades on scene
boundaries, and any question whose evidence is diffuse rather than localized —
the fovea's whole bet is that answers are localized. When the bet fails you
see it fail: confidence stalls and the stop reason says diminishing returns."

---

## Failure theater (bad beats are the honesty features)

- **Saccade returns "the video does not show X"** → "That's a few cents to
  learn where the answer *isn't* — and it says so instead of making something
  up. Watch the confidence: it didn't move." (This literally happened in
  rehearsal: a 4.2¢ dud at 00:04–02:04 — which a LATER question then reused
  from memory to answer for 0.6¢. Wasted cents become assets.)
- **CONTESTED fires live** → best possible accident: "Two frontier models just
  disagreed in public, for half a cent. Every other pipeline averages that
  away; this one writes it down and prices settling it."
- **BUDGET REFUSED / INHIBITION OF RETURN row** → "The meter just told the
  agent no. It plans around refusal."
- **Red error row** → "Failed calls are refunded — the bill only counts
  perception that delivered."
- **Confident-but-wrong** → the integrity line is the parachute: read the
  machine's own flag aloud, click the citation, let the clip adjudicate.
  Never argue with your own demo; agree with its self-doubt.

---

## The one-liner inventory

- "Everyone else builds a warehouse; we built a fovea."
- "Test-time compute for video — accuracy is a knob, priced in cents."
- "Search finds moments. Memory preserves meaning — with a receipt."
- "The graph is the memo table of an expensive oracle."
- "It argues for every cent before spending it."
- "Dense where questions landed, empty where nobody cared."
