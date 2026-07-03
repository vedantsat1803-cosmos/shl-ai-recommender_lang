"""
llm.py (LangChain-backed)
--------------------------
Provider-agnostic LLM access built on LangChain's chat model abstractions
instead of hand-rolled HTTP calls. Using LangChain here buys us:
  - one uniform .invoke(messages) interface across Anthropic/Groq/OpenAI,
    so swapping providers is a constructor change, not a rewrite;
  - LangChain's built-in retry/timeout handling instead of hand-rolled ones;
  - a natural place to later add LangChain callbacks/tracing if needed.

The agent only ever asks the model for two things:
  1. Structured JSON (intent classification + slot extraction).
  2. Short natural-language phrasing of a clarifying question or a
     comparison answer, ALWAYS constrained to facts we pass in (grounding).

The LLM is never the source of truth for which assessments exist or what
their URLs are - that always comes from catalog.py / the LangChain
retriever in retriever.py. If no API key is configured, or the call fails
for any reason, every caller in agent.py falls back to a deterministic
template so the service keeps working end-to-end.

Supported providers (checked in this order):
  - ANTHROPIC_API_KEY  -> langchain_anthropic.ChatAnthropic
  - GROQ_API_KEY        -> langchain_groq.ChatGroq
  - OPENAI_API_KEY      -> langchain_openai.ChatOpenAI
"""
import json
import os
import re
from functools import lru_cache
from typing import Optional

LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "12"))


def _extract_json(text: str) -> Optional[dict]:
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


@lru_cache(maxsize=1)
def _get_chat_model():
    """Returns a LangChain BaseChatModel for whichever provider has a key
    configured, or None if none are available. Cached so we build the
    client once per process."""
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
                timeout=LLM_TIMEOUT_S,
                max_tokens=600,
                temperature=0.2,
            )
        except Exception:  # noqa: BLE001
            pass
    if os.getenv("GROQ_API_KEY"):
        try:
            from langchain_groq import ChatGroq
            return ChatGroq(
                model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                timeout=LLM_TIMEOUT_S,
                max_tokens=600,
                temperature=0.2,
            )
        except Exception:  # noqa: BLE001
            pass
    if os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                timeout=LLM_TIMEOUT_S,
                max_tokens=600,
                temperature=0.2,
            )
        except Exception:  # noqa: BLE001
            pass
    return None


def call_llm_text(system: str, user: str) -> Optional[str]:
    """Returns raw text from whichever provider is configured, or None."""
    model = _get_chat_model()
    if model is None:
        return None
    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        response = model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return response.content if hasattr(response, "content") else str(response)
    except Exception:  # noqa: BLE001
        return None


def call_llm_json(system: str, user: str) -> Optional[dict]:
    text = call_llm_text(system, user)
    if text is None:
        return None
    return _extract_json(text)


def llm_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"))
