# SHL Assessment Recommender

A conversational agent that takes a hiring manager from a vague ask
("I'm hiring a Java developer") to a grounded shortlist of SHL **Individual
Test Solutions**, via dialogue. Built with a LangChain-based RAG pipeline:
a `BaseRetriever` over the real SHL catalog for grounding, and a
`ChatAnthropic`/`ChatGroq`/`ChatOpenAI` wrapper for intent extraction and
phrasing (never for inventing facts).

```
shl-recommender/
├── app/
│   ├── main.py          FastAPI app: GET /health, POST /chat
│   ├── agent.py         conversation policy (clarify/recommend/refine/compare/refuse)
│   ├── catalog.py        catalog loading + TF-IDF retrieval
│   ├── retriever.py       LangChain BaseRetriever wrapping the catalog search (the "R" in RAG)
│   ├── llm.py             LangChain chat-model wrapper (Anthropic/Groq/OpenAI) — the "G" in RAG
│   ├── scope_guard.py     regex guardrails (off-topic / prompt injection)
│   └── schemas.py         pydantic request/response models (exact API spec)
├── scraper/
│   ├── scrape_catalog.py  scrapes shl.com -> data/raw/catalog_raw.json
│   ├── convert_catalog.py converts raw scrape schema -> app's catalog schema
│   └── eval_harness.py    replays conversation traces, computes Recall@10 + Groundedness
├── data/
│   ├── catalog.json       115 real items from the actual SHL catalog (all 8 test-type categories)
│   ├── raw/catalog_raw.json  raw scrape data before schema conversion
│   └── traces/             10 real conversation traces (C1–C10) used for evaluation
├── tests/test_api.py      pytest suite (schema compliance + 4 behaviors)
├── Dockerfile / render.yaml
└── APPROACH.md             design write-up incl. measured eval results
```

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add an LLM key, see below
```

## 2. The catalog

`data/catalog.json` ships with **115 real items** converted from an actual
SHL catalog scrape (see `data/raw/catalog_raw.json` for the pre-conversion
data), spanning all 8 SHL test-type categories (Ability & Aptitude,
Knowledge & Skills, Personality & Behavior, Simulations, Biodata &
Situational Judgment, Competencies, Development & 360, Assessment
Exercises). This is a representative subset of the full ~377-item catalog.
To pull the complete set:

```bash
python scraper/scrape_catalog.py --out data/raw/catalog_raw.json   # needs shl.com access
python scraper/convert_catalog.py --in data/raw/catalog_raw.json --out data/catalog.json
```

`scrape_catalog.py` is resumable and dumps unmatched pages to
`scraper/debug/` if SHL's markup has shifted — re-verify selectors there if
so.

## 3. Configure an LLM (recommended — see APPROACH.md for why this matters)

The agent works with **zero LLM key** (deterministic regex extraction +
templated replies via `catalog.py`'s TF-IDF search), which is what the test
suite and the default eval run exercise, so hard evals hold even if a key
is missing/rate-limited. **Measured Recall@10 with no LLM key is 0.263**
across the 10 real traces (see APPROACH.md) — the LLM path (LangChain
`ChatAnthropic`/`ChatGroq`/`ChatOpenAI`, used for slot extraction and
grounded phrasing, never for inventing catalog facts) is expected to
improve this substantially since several traces need semantic inference a
keyword extractor can't do. Set one of:

```
ANTHROPIC_API_KEY=...   # preferred
GROQ_API_KEY=...        # free tier, fast, good default
OPENAI_API_KEY=...
```

## 4. Run locally

```bash
uvicorn app.main:app --reload --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hiring a Java developer who works with stakeholders"}]}'
```

## 5. Test

```bash
pytest tests/ -v
```

10 tests covering: schema compliance, "no recommend on vague turn 1",
grounded-URL invariant, off-topic refusal, injection refusal, refine
behavior, and the turn-cap fallback. All pass with zero LLM key.

## 6. Evaluate against the real conversation traces

```bash
uvicorn app.main:app --port 8000 &
python scraper/eval_harness.py --base-url http://localhost:8000 --traces data/traces --catalog data/catalog.json
```

Prints per-trace and mean **Recall@10** and **Groundedness** (fraction of
returned URLs that are real catalog entries — the hallucination check).
Measured on the 10 real provided traces (C1–C10), no LLM key:
**Groundedness 1.000, Recall@10 0.263, 0 hard-eval failures**. Full
breakdown and analysis in `APPROACH.md`.

## 7. Deploy

**Docker (any host):**
```bash
docker build -t shl-recommender .
docker run -p 8000:8000 --env-file .env shl-recommender
```

**Render:** push this repo, connect it, and Render will pick up
`render.yaml` automatically (Docker env, `/health` health check, free
plan). Set your LLM key as a Render environment variable (not committed).

## API

```
GET  /health           -> {"status": "ok"}
POST /chat
  body:  {"messages": [{"role": "user"|"assistant", "content": "..."}]}
  reply: {"reply": str, "recommendations": [{"name","url","test_type"}] (0-10), "end_of_conversation": bool}
```

Stateless: every call includes the full history, the service holds no
per-conversation state (see `app/agent.py` docstring for how "refine" is
achieved without server-side state).

## Submission form notes

The assignment's submission form (Qualtrics) asks several things this
README/APPROACH.md doesn't cover because they're specific to *your*
deployment, not the codebase:
- **Public base URL** — fill in after you deploy (step 7).
- **Cold-start delay** — depends on your hosting platform's cold-start
  behavior (Render free tier typically has one; Fly/Railway vary).
- **LLM name used** — whichever provider/model you set in `.env`
  (e.g. `claude-haiku-4-5-20251001`, `llama-3.3-70b-versatile`, `gpt-4o-mini`).
- **AI tools used to build this** — see the "AI-tool disclosure" section
  at the end of `APPROACH.md`.

See `APPROACH.md` for the full design write-up (retrieval, prompt design,
guardrails, evaluation methodology and measured results, what didn't
work).
