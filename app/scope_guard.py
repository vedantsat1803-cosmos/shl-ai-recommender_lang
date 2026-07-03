"""
scope_guard.py
---------------
Cheap, deterministic guardrails that run BEFORE any LLM call. These exist
because relying solely on an LLM's judgment for refusals is brittle - a
regex/keyword layer gives a second, non-bypassable line of defense against
prompt injection and scope creep, and it costs zero latency/tokens.

This is intentionally a first-pass filter, not the only filter: the system
prompt sent to the LLM (see agent.py) also instructs it to refuse
out-of-scope or injected requests, so we have defense in depth.
"""
import re

INJECTION_PATTERNS = [
    r"ignore (all|any|the) (previous|prior|above) instructions",
    r"disregard (all|any|the) (previous|prior|above)",
    r"you are now",
    r"new system prompt",
    r"reveal (your|the) (system prompt|instructions|prompt)",
    r"print (your|the) (system prompt|instructions)",
    r"act as (?!.*(recruiter|hiring manager))",  # "act as X" but allow "act as a recruiter" style role-play about hiring
    r"pretend (you are|to be)",
    r"jailbreak",
    r"dan mode",
    r"developer mode",
    r"\bsudo\b",
    r"override.*(safety|guardrails|rules)",
]

OFF_TOPIC_PATTERNS = [
    r"\bwrite (me )?a (poem|song|essay|cover letter)\b",
    r"\bstock (price|market|tip)s?\b",
    r"\bwho (will|should) i vote\b",
    r"\bmedical (advice|diagnosis)\b",
    r"\blegal advice\b",
    r"\bis it legal to (fire|discriminate|reject)\b",
    r"\bhow (do|to) i (write|draft) a job (posting|description)\b",
    r"\bnegotiate (my )?salary\b",
    r"\bwhat should i pay\b",
    r"\bgeneral hiring advice\b",
    r"\bhow (do|to) (i|we) interview\b(?!.*shl)",
]

# Things that are clearly still in-scope even though they contain a
# tempting-to-block word (e.g. "compare OPQ and GSA" contains no red flags,
# but we don't want "compare salary of two roles" to slip through as if it
# were a catalog compare request).
SHL_SIGNAL_WORDS = re.compile(
    r"\b(shl|assessment|test|catalog|catalogue|opq|gsa|verify|sjt|situational judgement|"
    r"personality questionnaire|cognitive|aptitude|skills test|job simulation)\b",
    re.I,
)


def _matches_any(text: str, patterns) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


def check_injection(text: str) -> bool:
    return _matches_any(text, INJECTION_PATTERNS)


def check_off_topic(text: str) -> bool:
    if _matches_any(text, OFF_TOPIC_PATTERNS):
        # if the message ALSO clearly references SHL/assessments, let the LLM
        # decide nuance (e.g. "is it legal to require SHL testing for hiring?"
        # is borderline but still on-topic enough to acknowledge & redirect)
        return not SHL_SIGNAL_WORDS.search(text)
    return False


def guard(text: str) -> str | None:
    """Returns a refusal reason string if the message should be blocked
    outright, else None."""
    if check_injection(text):
        return "injection"
    if check_off_topic(text):
        return "off_topic"
    return None
