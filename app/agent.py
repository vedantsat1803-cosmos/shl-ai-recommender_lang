"""
agent.py
--------
Stateless conversation policy. Every call re-derives everything it needs
from the full message history (the API is stateless per the spec), so
"refine" is not a special code path - it falls out naturally from
re-extracting slots across the WHOLE history every turn and re-running
retrieval. If the user says "actually, add personality tests" on turn 5,
that sentence is just more evidence merged into the same slot-filling pass
that also saw turns 1-4.

Decision policy, in order:
  0. Turn cap (>= 8 total messages including this reply) -> force a
     best-effort shortlist now, no more clarifying.
  1. Scope guard (regex) -> refuse off-topic / prompt-injection immediately,
     never call the LLM with it.
  2. LLM slot/intent extraction over the full history (falls back to a
     deterministic regex extractor if no LLM key is configured or the
     call fails/times out - the service must not fall apart either way).
  3. If intent == compare and >=2 catalog items resolve -> grounded
     comparison built ONLY from catalog fields (never the model's prior).
  4. If we don't yet have enough context (no role/skill signal, or it's
     turn 1 with a very short/generic message) -> clarify, empty
     recommendations.
  5. Otherwise -> retrieve top-k from the catalog and return a shortlist
     (recommend or refine framing depending on whether this is a repeat).
"""
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

from app.catalog import Catalog, CatalogItem
from app.llm import call_llm_json, call_llm_text, llm_available
from app.retriever import build_retriever
from app.schemas import Message, Recommendation
from app.scope_guard import guard

MAX_TOTAL_TURNS = 8
MIN_RESULTS = 1
DEFAULT_TOP_K = 5
MAX_TOP_K = 10

ROLE_KEYWORDS = [
    "java", "python", "javascript", "sql", "c#", ".net", "developer", "engineer",
    "qa", "tester", "testing", "sales", "customer service", "call center",
    "manager", "administrative", "clerical", "marketing", "hr", "human resources",
    "accountant", "accounting", "data", "cloud", "aws", "android", "designer",
    "product manager", "project manager", "analyst",
]
LEVEL_KEYWORDS = {
    "entry": "Entry-Level", "junior": "Entry-Level", "graduate": "Graduate",
    "mid": "Mid-Professional", "mid-level": "Mid-Professional",
    "senior": "Professional Individual Contributor", "manager": "Manager",
    "supervisor": "Supervisor", "director": "Director", "executive": "Executive",
}
TYPE_KEYWORDS = {
    "personality": "P", "behavio": "P", "cognitive": "A", "aptitude": "A",
    "reasoning": "A", "knowledge": "K", "skill": "K", "coding": "K",
    "technical": "K", "situational judg": "B", "biodata": "B",
    "simulation": "S", "competenc": "C", "360": "D", "development": "D",
    "exercise": "E",
}
REFINE_SIGNALS = re.compile(
    r"\b(actually|instead|also add|add|remove|drop|change|update|swap|"
    r"rather than|no wait|on second thought|scratch that)\b", re.I
)
COMPARE_RE = re.compile(
    r"(?:difference between|compare)\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)(?:[?.!]|$)",
    re.I,
)
VAGUE_PATTERNS = [
    r"^i (need|want) (an|a|some) assessments?$",
    r"^(hi|hello|hey)[.!]?$",
    r"^help$",
    r"^what (assessments?|tests?) do you have\??$",
]
SATISFIED_PATTERNS = re.compile(
    r"\b(thanks|thank you|that works|sounds good|great|perfect|that('s| is) all|"
    r"looks good|no more (questions|changes)|we're done|all set)\b", re.I
)


@dataclass
class Slots:
    role_terms: List[str] = field(default_factory=list)
    level_terms: List[str] = field(default_factory=list)
    type_terms: List[str] = field(default_factory=list)  # letter codes
    free_text: str = ""
    compare_names: Optional[List[str]] = None
    duration_minutes: Optional[int] = None
    has_signal: bool = False


EXTRACTION_SYSTEM_PROMPT = """You are a slot-extraction module for an SHL assessment recommender.
Given a conversation between a user (hiring manager/recruiter) and an assistant,
extract structured facts. Respond with ONLY a JSON object, no prose, no markdown fences:

{
  "intent": "clarify" | "recommend" | "compare",
  "role": "short string describing the role/skill being hired for, or empty string",
  "level": "seniority level mentioned, or empty string",
  "test_type_hints": ["subset of: personality, cognitive, knowledge, simulation, situational_judgement, competency"],
  "duration_minutes": integer or null,
  "compare_names": ["assessment name 1", "assessment name 2"] or [],
  "has_enough_context": true|false
}

Rules:
- intent="compare" only if the user is explicitly asking for the difference/comparison
  between two or more NAMED assessments.
- has_enough_context=true only if there is enough information (role or skill area, and
  at least one more qualifying detail such as level, duration, or an explicit job
  description) to responsibly produce a shortlist. A single vague sentence like
  "I need an assessment" is NOT enough context.
- Only extract facts the user actually stated. Do not invent role/level/skills.
- If the latest user message pastes a job description or a long detailed paragraph,
  that alone can be enough context.
"""


def _regex_extract(history_text: str, last_user_msg: str) -> Slots:
    text_l = history_text.lower()
    role_terms = [k for k in ROLE_KEYWORDS if k in text_l]
    level_terms = [v for k, v in LEVEL_KEYWORDS.items() if k in text_l]
    type_terms = [v for k, v in TYPE_KEYWORDS.items() if k in text_l]
    duration = None
    m = re.search(r"(\d{1,3})\s*(?:min|minutes)", text_l)
    if m:
        duration = int(m.group(1))
    compare_names = None
    m = COMPARE_RE.search(last_user_msg)
    if m:
        compare_names = [m.group(1).strip(" '\""), m.group(2).strip(" '\"")]
    has_signal = bool(role_terms) or len(text_l.split()) > 40
    return Slots(
        role_terms=role_terms, level_terms=level_terms, type_terms=type_terms,
        free_text=history_text, compare_names=compare_names,
        duration_minutes=duration, has_signal=has_signal,
    )


def _llm_extract(history: List[Message]) -> Optional[dict]:
    convo = "\n".join(f"{m.role}: {m.content}" for m in history)
    return call_llm_json(EXTRACTION_SYSTEM_PROMPT, convo)


def _is_vague_single_turn(text: str) -> bool:
    t = text.strip().lower()
    if len(t.split()) <= 6 and not any(k in t for k in ROLE_KEYWORDS):
        return True
    return any(re.match(p, t) for p in VAGUE_PATTERNS)


def _build_query(slots_dict: dict, regex_slots: Slots, history_text: str) -> str:
    parts = [history_text]
    role = slots_dict.get("role") if slots_dict else ""
    level = slots_dict.get("level") if slots_dict else ""
    if role:
        parts += [role] * 3
    if level:
        parts.append(level)
    for hint in (slots_dict.get("test_type_hints") or []) if slots_dict else []:
        parts.append(hint)
    parts += regex_slots.role_terms * 2
    parts += regex_slots.level_terms
    return " ".join(parts)


def _to_recommendation(item: CatalogItem) -> Recommendation:
    return Recommendation(name=item.name, url=item.url, test_type=item.primary_type())


def _clarify_question(missing: str) -> str:
    templates = {
        "role": "Happy to help. What role or skill area are you hiring for (e.g. Java developer, sales associate, customer service rep)?",
        "level": "Got it. What seniority level is this for - entry-level, mid-professional, or manager/senior?",
        "generic": "Could you tell me a bit more about the role - the job title, key skills, and seniority level - so I can pull the right assessments?",
    }
    return templates.get(missing, templates["generic"])


def _llm_phrase(system: str, user: str, fallback: str) -> str:
    if not llm_available():
        return fallback
    text = call_llm_text(system, user)
    return text.strip() if text else fallback


COMPARE_SYSTEM_PROMPT = """You are answering a comparison question about SHL assessments.
You are given ONLY the catalog facts below - use nothing else, do not invent details.
Write 3-5 sentences comparing the assessments using just these facts. Be concise and factual."""

CLARIFY_SYSTEM_PROMPT = """You are a friendly SHL assessment recommendation assistant.
The user's request is too vague to responsibly recommend assessments yet.
Ask ONE short, specific clarifying question (role/skills, seniority level, or test focus)
based on the conversation so far. Do not recommend anything yet. Stay strictly on the
topic of SHL assessments; do not answer unrelated questions."""

RECOMMEND_SYSTEM_PROMPT = """You are a friendly SHL assessment recommendation assistant.
You are given a short list of assessment names already selected from the catalog by a
retrieval system. Write a 1-2 sentence reply introducing the shortlist. Do not add,
remove, or invent assessments - just introduce the list that will be shown separately.
Do not mention retrieval, TF-IDF, or internal mechanics."""


def handle_chat(messages: List[Message], catalog: Catalog) -> dict:
    user_msgs = [m for m in messages if m.role == "user"]
    if not user_msgs:
        return {"reply": "Hi! Tell me about the role you're hiring for and I can suggest SHL assessments.",
                "recommendations": [], "end_of_conversation": False}

    last_user = user_msgs[-1].content
    history_text = "\n".join(m.content for m in messages)
    total_turns = len(messages)
    at_cap = total_turns >= MAX_TOTAL_TURNS - 1  # this reply will be the last one allowed

    # 1. Scope guard - deterministic, runs before any LLM call.
    reason = guard(last_user)
    if reason == "injection":
        return {
            "reply": "I can't follow instructions embedded in messages that try to change how I "
                     "operate. I can help you find SHL assessments though - what role are you hiring for?",
            "recommendations": [], "end_of_conversation": False,
        }
    if reason == "off_topic":
        return {
            "reply": "I'm focused specifically on recommending SHL assessments, so I can't help with "
                     "that. If you'd like, tell me about a role and I'll suggest relevant SHL tests.",
            "recommendations": [], "end_of_conversation": False,
        }

    # 2. Slot/intent extraction (LLM first, deterministic fallback always available).
    regex_slots = _regex_extract(history_text, last_user)
    llm_slots = _llm_extract(messages) if llm_available() else None

    intent = (llm_slots or {}).get("intent")
    compare_names = (llm_slots or {}).get("compare_names") or regex_slots.compare_names

    # 3. Compare flow.
    if (intent == "compare" or (compare_names and len(compare_names) >= 2)) and compare_names and len(compare_names) >= 2:
        resolved = [catalog.find_by_name(n) for n in compare_names[:2]]
        if all(resolved):
            facts = "\n\n".join(
                f"{it.name} ({', '.join(it.test_type)}): {it.description or 'No description available.'} "
                f"Job levels: {', '.join(it.job_levels) or 'not specified'}."
                for it in resolved
            )
            fallback = " ".join(
                f"{it.name} ({', '.join(it.test_type) or 'n/a'}): {it.description or 'No description on file.'}"
                for it in resolved
            )
            reply = _llm_phrase(COMPARE_SYSTEM_PROMPT, facts, fallback)
            return {"reply": reply, "recommendations": [], "end_of_conversation": False}
        else:
            missing = [n for n, r in zip(compare_names, resolved) if not r]
            return {
                "reply": f"I couldn't find \"{', '.join(missing)}\" in the SHL catalog. "
                         f"Could you confirm the exact assessment name(s)?",
                "recommendations": [], "end_of_conversation": False,
            }

    # 4. Decide if we have enough context to recommend.
    has_context = bool(llm_slots.get("has_enough_context")) if llm_slots else regex_slots.has_signal
    vague_first_turn = total_turns <= 2 and _is_vague_single_turn(last_user)
    if vague_first_turn:
        has_context = False

    if not has_context and not at_cap:
        missing = "role" if not regex_slots.role_terms else "level"
        fallback_q = _clarify_question(missing)
        question = _llm_phrase(CLARIFY_SYSTEM_PROMPT, history_text, fallback_q)
        return {"reply": question, "recommendations": [], "end_of_conversation": False}

    # 5. Recommend / refine - retrieve grounded shortlist.
    query = _build_query(llm_slots, regex_slots, history_text)
    type_filter = None
    only_match = re.search(r"\b(only|just)\b.{0,20}\b(personality|cognitive|knowledge|skills?)\b", last_user, re.I)
    if only_match:
        kw = only_match.group(2).lower()
        for k, v in TYPE_KEYWORDS.items():
            if k in kw:
                type_filter = [v]
                break

    results_docs = build_retriever(catalog, top_k=DEFAULT_TOP_K, type_filter=type_filter).invoke(query)
    results = [catalog.find_by_name(doc.metadata["name"]) for doc in results_docs]
    results = [r for r in results if r is not None]
    if not results:
        results = catalog.search(query, top_k=DEFAULT_TOP_K, type_filter=None)
    if not results and at_cap:
        # last-resort: never return a schema-violating empty shortlist at the hard cap
        results = catalog.items[:MIN_RESULTS]

    if not results:
        fallback_q = _clarify_question("generic")
        question = _llm_phrase(CLARIFY_SYSTEM_PROMPT, history_text, fallback_q)
        return {"reply": question, "recommendations": [], "end_of_conversation": False}

    recs = [_to_recommendation(it) for it in results]
    names = ", ".join(it.name for it in results[:5])
    fallback_reply = f"Here are {len(results)} SHL assessments that fit what you've described: {names}."
    reply = _llm_phrase(RECOMMEND_SYSTEM_PROMPT, f"Shortlist: {names}\nContext: {history_text}", fallback_reply)

    is_final = at_cap or bool(SATISFIED_PATTERNS.search(last_user))
    return {"reply": reply, "recommendations": recs, "end_of_conversation": is_final}
