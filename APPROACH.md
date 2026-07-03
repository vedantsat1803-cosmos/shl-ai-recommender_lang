# Approach Document — SHL Assessment Recommender

## Design choices

**Statelessness drove the architecture.** Every `/chat` call carries the
full history, so instead of maintaining conversation state (slots, a
running shortlist, a dialogue-state-machine phase), I re-derive everything
from the transcript on every turn. Concretely: `agent.py` extracts a slot
set (role, level, test-type hints, comparison targets, "enough context?")
from the *whole* history each time, then decides clarify vs. recommend vs.
compare vs. refuse. This has one big payoff: "refine" needs no special
code path. "Actually, also add personality tests" is just one more
sentence the extractor sees; it naturally merges into the same slot set
that produced the original shortlist, and re-running retrieval picks up
the change. I initially planned a separate `refine` handler that diffed
against a "previous shortlist" reconstructed from the assistant's last
message — it worked, but was strictly more code for the same behavior and
more fragile (parsing my own prior NL reply to recover structured state is
exactly the kind of hidden coupling that breaks under a non-deterministic
conversation). Deleting it and leaning on stateless re-extraction was a
clear improvement.

**Retrieval is TF-IDF + cosine similarity, not embeddings or an LLM
re-ranker.** Every recommended item must come from the scraped catalog and
carry a real URL — there is zero tolerance for hallucinated names or
links. TF-IDF is deterministic (same input → same output, easy to unit
test), needs no embedding API budget, and is trivially explainable and
debuggable. Its ceiling is lower than an embedding model on tricky
paraphrases, but the accompanying job-description text tends to share
vocabulary with the catalog's own descriptions ("Java", "stakeholder",
"SQL"), which is exactly where lexical retrieval is strongest. I do inject
domain synonyms (test-type letters → their full names, e.g. "K" → "Knowledge
& Skills") into the indexed text blob so a query like "coding test" matches
items indexed only under the letter "K".

**The LLM's job is narrow on purpose: intent/slot extraction + phrasing,
never fact generation.** `llm.py` is a thin, provider-agnostic wrapper
(Anthropic → Groq → OpenAI, in that order, whichever key is present) used
for exactly two things: (1) structured JSON extraction of
role/level/test-type/compare-targets/has-enough-context from the
conversation, and (2) turning already-retrieved facts into a natural
sentence (a clarifying question, or a comparison built strictly from two
catalog rows' `description`/`test_type`/`job_levels` fields — the compare
system prompt explicitly says "use nothing else, do not invent details").
If the LLM call fails, times out, or no key is configured, every code path
has a deterministic template/regex fallback, so the service degrades
gracefully instead of crashing — this was a hard requirement given the 30s
per-call timeout and "non-deterministic conversation must not make the
system fall apart."

**Guardrails are layered, and the cheap layer runs first.** A regex layer
(`scope_guard.py`) catches obvious prompt-injection phrasing ("ignore
previous instructions", "reveal your system prompt") and off-topic asks
(legal/salary/general hiring advice) *before* any LLM call — zero latency,
zero bypass risk from a jailbroken model. The system prompts given to the
LLM add a second layer for subtler cases the regex misses. Anything the
guard flags never reaches recommendation logic; the reply reorients the
user toward what the agent can do.

**Turn-cap handling.** The assignment caps conversations at 8 turns. Once
the running message count means this reply is the last one the harness
will accept, the agent stops asking clarifying questions and returns its
best-effort shortlist from whatever context exists (falling back to
top-N-by-nothing rather than a broken empty array), so a stalled
clarification loop can never leave the hard-eval "always return a
recommendations array when appropriate" unmet.

## Retrieval / grounding setup (LangChain RAG)

The retrieval step is an explicit LangChain component: `app/retriever.py` wraps
the catalog's TF-IDF search inside a `langchain_core.retrievers.BaseRetriever`
subclass (`SHLCatalogRetriever`), returning LangChain `Document` objects with
`name`/`url`/`test_type` in metadata. `app/agent.py` calls
`build_retriever(catalog, ...).invoke(query)` rather than hitting the catalog
directly — this is the "R" in RAG: retrieval is a swappable, inspectable step,
not inlined into the generation logic. `app/llm.py` is the "G": it wraps
`langchain_anthropic.ChatAnthropic` / `langchain_groq.ChatGroq` /
`langchain_openai.ChatOpenAI` behind one interface, selected by whichever API
key is present, so provider swaps are a constructor change. The LLM only ever
sees retrieved `Document` content — it is never the source of a name or URL,
which is what keeps groundedness at 1.0 (see below) even when the LLM's
phrasing is imperfect.

`catalog.py` builds one TF-IDF vector per assessment from
`name (×2 weight) + description + expanded test-type words + job levels`
(`ngram_range=(1,2)`, English stopwords removed). A query is the concatenation
of the raw conversation text plus extracted role/level/type terms. An optional
hard type-filter kicks in only on explicit restriction language ("only show
personality tests"); "add X" is handled by boosting the query, not filtering,
so it stays additive rather than replacing the existing shortlist.

## Evaluation approach and results

**Hard evals / schema compliance** (`tests/test_api.py`, 10 cases, all passing
with zero LLM key configured): schema compliance on every response, "never
recommend on a vague turn-1 message," the grounded-URL invariant, off-topic
refusal, injection refusal, refine-updates-shortlist, turn-cap fallback.

**Retrieval quality, groundedness, and recall** (`scraper/eval_harness.py`):
I replayed the 10 provided conversation traces (C1–C10) against the live
`/chat` endpoint and computed, per trace and in aggregate:
- **Groundedness** — fraction of returned URLs that exist in the real scraped
  catalog (the hallucination check). **Measured: 1.000 across all 10 traces**
  — every single recommendation the agent ever returned was a real catalog
  entry with a real URL. This held even on traces where the *content* of the
  shortlist was wrong, which is the important separation: the agent never
  fabricates an assessment, it just sometimes retrieves the wrong one.
- **Recall@10** against each trace's expected shortlist. **Measured: 0.263
  mean** running with **no LLM key configured** (i.e. TF-IDF + regex slot
  extraction only, the guaranteed-available fallback path). This number is
  the honest floor, not the target — it's what the system does with zero
  external dependencies. The regex extractor catches obvious lexical
  signals (role keywords, "AWS", "Docker", "SQL") but misses the semantic
  matches an LLM would catch: e.g. connecting "CXOs, director-level, 15+
  years experience" to OPQ32r/Leadership Report (trace C1, recall 0.0) needs
  world knowledge no keyword list has. Traces with more literal keyword
  overlap between the conversation and catalog descriptions (C5, C6, C9 —
  Java/AWS/Docker, Safety/Dependability) scored 0.4–0.6; traces requiring
  inference from role/seniority language alone (C1, C7, C8, C10) scored 0.0.
- **Hard-eval failures** (turn cap exceeded or any hallucinated URL):
  **0/10**. The turn cap and schema invariants held on every trace regardless
  of retrieval quality.

I did not have an LLM API key available in the environment that built this
submission (see "What didn't work" below), so I could not measure the
LLM-assisted extraction path end-to-end. Based on the regex-vs-LLM design
split in `agent.py` (`_regex_extract` vs `_llm_extract`), I'd expect recall
to improve substantially once a key is configured, since the LLM extractor
is asked to reason about seniority, domain, and intent rather than pattern-match
keywords — but that's a prediction, not a measured result, and I'm flagging it
as such rather than claiming a number I didn't observe.

**Manual smoke tests**: multi-turn `curl` transcripts for all four behaviors
(clarify / recommend / refine / compare) plus off-topic and injection refusal
are in the README, run against the live server with the real 115-item catalog.

## What didn't work / what I'd change with more time

- An earlier version filtered strictly by test-type letter whenever *any*
  type word appeared in the conversation. This broke "add personality
  tests to the shortlist," which should be additive against the existing
  Java-skills shortlist, not a full replacement. Switched to query-boosting
  instead of filtering, reserving hard filtering for explicit "only/just X."
- **No LLM API key was available in the sandbox that built this
  submission**, so the LLM-assisted extraction path (`_llm_extract` in
  `agent.py`, and the LangChain `ChatAnthropic`/`ChatGroq`/`ChatOpenAI`
  wrapper in `llm.py`) is implemented and unit-tested for its fallback
  behavior, but not evaluated end-to-end against the 10 traces — the 0.263
  mean Recall@10 reported above is the regex-only floor. Before submitting,
  add a key and re-run `scraper/eval_harness.py`; I expect a meaningful
  recall improvement since several failing traces (C1, C7, C8, C10) need
  semantic inference ("CXO/director, 15+ years" → OPQ32r + Leadership
  Report) that keyword matching structurally cannot do.
- I did not have live internet access to `shl.com` while writing this code
  initially, so `data/catalog.json` started as a 24-item hand-verified seed.
  The user then supplied the real scraped catalog (raw schema:
  entity_id/name/link/keys/remote/adaptive/...), which I converted via
  `scraper/convert_catalog.py` into the app's schema — `data/catalog.json`
  now holds 115 real items spanning all 8 SHL test-type categories. This is
  a representative subset of the full ~377-item catalog described in the
  assignment; `scraper/scrape_catalog.py` is still the path to the complete
  set if a fuller crawl is needed before final submission.
- With more time I'd add a small semantic fallback (a local sentence
  embedding model, still as a LangChain retriever swap — that's exactly
  what `retriever.py` was built to make easy) behind TF-IDF for
  paraphrase-heavy queries, and extend `eval_harness.py`'s groundedness
  check into a full behavior-probe suite (off-topic refusal rate,
  hallucination rate per turn, edit-honoring rate) rather than the two
  metrics currently computed.

## AI-tool disclosure

Used Claude (via this chat interface) for scaffolding the FastAPI
structure, the scraper's defensive parsing helpers, the LangChain
retriever/LLM wrapper, and drafting these docs. The catalog conversion
script (`scraper/convert_catalog.py`) and the trace-to-eval-harness
conversion (`data/traces/*.json`, derived from the 10 provided C1–C10
conversation transcripts) were also built with Claude's help but verified
by running the actual test suite and eval harness locally — the recall and
groundedness numbers above are real measured output, not estimates.
All design decisions (stateless refine, TF-IDF-via-LangChain-retriever
over raw embeddings, layered guardrails, LLM-narrow-scope, LangChain for
the LLM/RAG layers per the assignment's stated requirement) were made and
verified by running the test suite, the eval harness against the real
traces, and manual `curl` smoke tests against the live server before
writing them up.
