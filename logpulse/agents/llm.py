"""The ONLY place that creates the LLM.

LLM_MODEL in .env, e.g. `anthropic:<model>`, `openai:<model>`, `google_genai:<model>`, `ollama:<model>`.
Provider package + key are supplied by the team later. Until then get_llm() returns None and every agent runs
its rules path. Every call: timeout, one retry, then None (= caller uses its rules fallback).
"""
import json
import os
import re
 
TIMEOUT_S = 30
KEY_FOR = {"google_genai": "GOOGLE_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?![\d.])")
_HOST = re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+(?:com|net|org|edu|hk|cn|io|local|lan|internal)\b(?::\d+)?")


def model_name() -> str | None:
    return os.environ.get("LLM_MODEL") or None


def get_llm():
    """Chat model or None (LLM_MODEL unset, package missing, or init failed)."""
    name = model_name()
    if not name:
        return None
    key = KEY_FOR.get(name.split(":", 1)[0])
    if key and not os.environ.get(key):
        print(f"[llm] {name!r} needs {key} in .env (empty). Using the rules path.")
        return None
    try:
        from langchain.chat_models import init_chat_model     # needs `langchain` + the provider package
        return init_chat_model(name, timeout=TIMEOUT_S, max_retries=0, temperature=0)
    except Exception as e:                                      # noqa: BLE001 - any failure -> rules path
        print(f"[llm] could not create {name!r}: {e}. Using the rules path.")
        return None


def mask_text(text: str) -> str:
    """Hide IPs and hostnames before text goes to a hosted LLM."""
    return _HOST.sub("<HOST>", _IP.sub("<IP>", text))


def call_json(llm, system: str, user: str) -> dict | None:
    """Ask for a JSON answer. Timeout + one retry; None on any failure."""
    if llm is None:
        return None
    from langchain_core.messages import HumanMessage, SystemMessage
    msgs = [SystemMessage(content=system + "\nAnswer with one JSON object only."),
            HumanMessage(content=mask_text(user))]
    for _ in range(2):
        try:
            out = llm.invoke(msgs).content
            out = out if isinstance(out, str) else json.dumps(out)
            m = re.search(r"\{.*\}", out, re.S)
            return json.loads(m.group(0)) if m else None
        except Exception as e:                                   # noqa: BLE001
            print(f"[llm] call failed: {e}")
    return None
