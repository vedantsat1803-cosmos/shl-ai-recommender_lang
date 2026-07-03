"""
eval_harness.py
----------------
Local stand-in for SHL's automated replay harness, so you can iterate before
submitting. Put the downloaded trace files (from the assignment's "10 public
conversation traces" zip) into data/traces/*.json - if a trace has
pre-scripted user turns, we just replay them; if a trace only has a
persona + fact sheet (no scripted turns), we simulate the user with an LLM
that answers truthfully from the fact sheet, exactly like the real harness
described in the assignment.

Expected trace schema (adjust the loader below if the real files differ -
these were not downloadable from inside the sandbox that wrote this code,
since the zip link needs a live browser session):

{
  "persona": "Hiring manager for a mid-level backend role",
  "facts": {"role": "Java developer", "level": "mid", "years_experience": 4, ...},
  "scripted_user_turns": ["Hiring a Java developer...", "Mid-level, ~4 years"],
  "expected_shortlist": ["Java 8 (New)", "OPQ32r"]
}

Usage:
    python scraper/eval_harness.py --base-url http://localhost:8000 --traces data/traces
"""
import argparse
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.llm import call_llm_text, llm_available  # noqa: E402

SIM_USER_SYSTEM = """You are role-playing a hiring manager in a conversation with an
assessment-recommendation chatbot. Your persona and known facts are given below.
Answer the assistant's latest question truthfully using ONLY these facts. If asked
about something not in your facts, say you have no preference. Keep replies short
(1-2 sentences), like a real user typing in a chat box. If the assistant has just
given you a shortlist of assessments, reply with something like "That looks good,
thanks!" and nothing else."""


def recall_at_k(expected: list[str], got: list[str], k: int = 10) -> float:
    if not expected:
        return 1.0
    expected_l = {e.lower() for e in expected}
    got_l = {g.lower() for g in got[:k]}
    hit = len(expected_l & got_l)
    return hit / len(expected_l)


def simulate_user_turn(persona: str, facts: dict, history: list[dict]) -> str:
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    prompt = f"Persona: {persona}\nFacts: {json.dumps(facts)}\n\nConversation so far:\n{convo}\n\nYour next reply:"
    text = call_llm_text(SIM_USER_SYSTEM, prompt)
    return (text or "That works, thanks.").strip()


def groundedness(catalog_urls: set, got_recs: list[dict]) -> float:
    """Fraction of returned recommendations whose URL exists in the real
    catalog. This is the hallucination check: 1.0 means every URL the
    agent returned is a real, scraped catalog entry."""
    if not got_recs:
        return 1.0
    valid = sum(1 for r in got_recs if r.get("url") in catalog_urls)
    return valid / len(got_recs)


def run_trace(base_url: str, trace: dict, max_turns: int = 8) -> dict:
    history: list[dict] = []
    scripted = trace.get("scripted_user_turns")
    final_recs: list[dict] = []
    end = False

    for turn in range(max_turns):
        if scripted and turn < len(scripted):
            user_text = scripted[turn]
        elif not scripted and llm_available():
            user_text = simulate_user_turn(trace.get("persona", ""), trace.get("facts", {}), history)
        else:
            break
        history.append({"role": "user", "content": user_text})

        resp = httpx.post(f"{base_url}/chat", json={"messages": history}, timeout=30)
        resp.raise_for_status()
        body = resp.json()
        history.append({"role": "assistant", "content": body["reply"]})
        if body["recommendations"]:
            final_recs = body["recommendations"]
        if body["end_of_conversation"]:
            end = True
            break

    expected = trace.get("expected_shortlist", [])
    final_names = [r["name"] for r in final_recs]
    return {
        "recall_at_10": recall_at_k(expected, final_names, 10),
        "final_recs": final_names,
        "final_recs_raw": final_recs,
        "expected": expected,
        "turns": len(history),
        "ended": end,
        "transcript": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--traces", default="data/traces")
    ap.add_argument("--catalog", default="data/catalog.json")
    args = ap.parse_args()

    trace_dir = Path(args.traces)
    trace_files = sorted(trace_dir.glob("*.json"))
    if not trace_files:
        print(f"No trace files found in {trace_dir}. Download the assignment's trace zip "
              f"and unzip it there first.")
        return

    catalog_data = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    catalog_urls = {item["url"] for item in catalog_data}

    total_recall, total_groundedness = 0.0, 0.0
    hard_eval_failures = 0
    for tf in trace_files:
        trace = json.loads(tf.read_text(encoding="utf-8"))
        result = run_trace(args.base_url, trace)
        g = groundedness(catalog_urls, result["final_recs_raw"])
        total_recall += result["recall_at_10"]
        total_groundedness += g
        schema_ok = result["turns"] <= 8
        if not schema_ok or g < 1.0:
            hard_eval_failures += 1
        print(f"{tf.name}: recall@10={result['recall_at_10']:.2f} groundedness={g:.2f} "
              f"turns={result['turns']} ended={result['ended']} "
              f"got={result['final_recs']}")

    n = len(trace_files)
    print(f"\n--- Summary across {n} traces ---")
    print(f"Mean Recall@10:      {total_recall / n:.3f}")
    print(f"Mean Groundedness:   {total_groundedness / n:.3f}  "
          f"(1.0 = every returned URL is a real catalog entry, i.e. zero hallucination)")
    print(f"Hard-eval failures:  {hard_eval_failures}/{n} (turn cap exceeded or any hallucinated URL)")


if __name__ == "__main__":
    main()
