"""The ONLY place that creates and invokes the LLM.

Configured solely via environment variables:
- LLM_MODEL: primary model string (<provider>:<model>)
- LLM_FALLBACK_MODELS: comma-separated fallback model strings, tried in order
- LLM_TIMEOUT_S: request timeout in seconds (default 60)
- LLM_MAX_RETRIES: transient retries per model (default 1)
- LLM_TEMPERATURE: sampling temperature (default 0)

Provider packages are optional imports; missing packages or failed calls log a clear
message and fall through to the next fallback model, and finally to the rules path.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Type, TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)

_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?![\d.])")
_HOST = re.compile(
    r"\b(?:[a-zA-Z0-9-]+\.)+"
    r"(?:com|net|org|edu|gov|mil|hk|cn|io|co|uk|de|fr|jp|in|eu|ai|dev|app|cloud|local|lan|internal|corp|intra|home|arpa)"
    r"\b(?::\d+)?"
)


@dataclass
class LLMCallResult:
    parsed: Any = None
    model_used: str | None = None
    fallbacks_tried: list[dict] = field(default_factory=list)
    latency_s: float = 0.0
    used_structured_output: bool = False
    repaired: bool = False


def model_name() -> str | None:
    return (os.environ.get("LLM_MODEL") or "").strip() or None


def fallback_models() -> list[str]:
    raw = os.environ.get("LLM_FALLBACK_MODELS") or ""
    return [m.strip() for m in raw.split(",") if m.strip()]


def candidate_models() -> list[str]:
    """Ordered, deduplicated list of configured model strings [primary, *fallbacks]."""
    out: list[str] = []
    for m in [model_name(), *fallback_models()]:
        if m and m not in out:
            out.append(m)
    return out


def llm_timeout_s() -> float:
    val = os.environ.get("LLM_TIMEOUT_S")
    return float(val) if val else 60.0


def llm_max_retries() -> int:
    val = os.environ.get("LLM_MAX_RETRIES")
    return max(0, int(val)) if val else 1


def llm_temperature() -> float:
    val = os.environ.get("LLM_TEMPERATURE")
    return float(val) if val else 0.0


def is_local_model(name: str | None) -> bool:
    """Treat `ollama:` as local; everything else is treated as remote (masked)."""
    return bool(name and name.strip().lower().startswith("ollama:"))


def mask_text(text: str) -> str:
    """Hide IPs and hostnames before text goes to a remote LLM."""
    return _HOST.sub("<HOST>", _IP.sub("<IP>", text))


def prepare_text_for_model(text: str, model_str: str | None) -> str:
    """Mask IPs/hostnames unless the target model is local."""
    return text if is_local_model(model_str) else mask_text(text)


def _init_chat_model(name: str):
    """Create a LangChain chat model via init_chat_model; raises on missing package/error."""
    from langchain.chat_models import init_chat_model

    return init_chat_model(
        name,
        timeout=llm_timeout_s(),
        max_retries=0,
        temperature=llm_temperature(),
    )


def get_llm(model_str: str | None = None):
    """Return a chat model for `model_str` (or first working candidate), or None -> rules path."""
    candidates = [model_str] if model_str else candidate_models()
    for name in candidates:
        if not name:
            continue
        try:
            return _init_chat_model(name)
        except Exception as e:  # noqa: BLE001 - optional provider packages / init failure
            msg = f"[llm] could not create {name!r}: {e}. Trying next fallback."
            log.warning(msg)
            print(msg)
    return None


def _extract_json_dict(raw_out: Any) -> dict:
    if isinstance(raw_out, BaseModel):
        return raw_out.model_dump()
    if isinstance(raw_out, dict):
        return raw_out
    text = raw_out if isinstance(raw_out, str) else json.dumps(raw_out)
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    blob = fence.group(1) if fence else None
    if blob is None:
        m = re.search(r"\{.*\}", text, re.S)
        blob = m.group(0) if m else None
    if blob is None:
        raise ValueError("No JSON object found in model output")
    data = json.loads(blob)
    if not isinstance(data, dict):
        raise ValueError("Top-level JSON must be an object")
    return data


def _invoke_text_with_repair(
    chat: Any,
    schema: Type[TModel],
    system: str,
    user: str,
    retries: int,
) -> tuple[TModel, bool]:
    from langchain_core.messages import HumanMessage, SystemMessage

    sys_msg = SystemMessage(content=system + "\nAnswer with one valid JSON object only.")
    usr_msg = HumanMessage(content=user)

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = chat.invoke([sys_msg, usr_msg])
            content = getattr(resp, "content", resp)
            try:
                data = _extract_json_dict(content)
                return schema.model_validate(data), False
            except (ValueError, json.JSONDecodeError, ValidationError) as parse_err:
                # One repair retry when JSON/schema validation fails
                repair_prompt = (
                    f"Your previous output could not be parsed/validated ({parse_err}). "
                    f"Previous output: {str(content)[:500]}\n"
                    f"Return ONLY one valid JSON object matching schema {schema.__name__}."
                )
                resp2 = chat.invoke([sys_msg, usr_msg, HumanMessage(content=repair_prompt)])
                content2 = getattr(resp2, "content", resp2)
                data2 = _extract_json_dict(content2)
                return schema.model_validate(data2), True
        except Exception as e:  # noqa: BLE001
            last_err = e
            log.warning("[llm] text-JSON attempt %d failed: %s", attempt + 1, e)
    assert last_err is not None
    raise last_err


def call_structured(
    schema: Type[TModel],
    system: str,
    user: str,
    *,
    llm: Any = None,
    llm_model_str: str | None = None,
) -> LLMCallResult:
    """Request Pydantic-typed output across configured models (structured output -> JSON+repair -> None)."""
    t_total = time.perf_counter()
    fallbacks: list[dict] = []
    retries = llm_max_retries()

    if llm is not None:
        candidates: list[tuple[str, Any]] = [(llm_model_str or model_name() or "custom", llm)]
    else:
        candidates = [(m, None) for m in candidate_models()]

    for name, prebuilt in candidates:
        t0 = time.perf_counter()
        sys_masked = prepare_text_for_model(system, name)
        usr_masked = prepare_text_for_model(user, name)
        try:
            chat = prebuilt if prebuilt is not None else _init_chat_model(name)
        except Exception as e:  # noqa: BLE001
            msg = f"[llm] init failed for {name!r}: {e}. Moving to next fallback."
            log.warning(msg)
            print(msg)
            fallbacks.append({"model": name, "stage": "init", "error": str(e)})
            continue

        # 1. Try provider structured-output / tool support when available
        if hasattr(chat, "with_structured_output"):
            try:
                from langchain_core.messages import HumanMessage, SystemMessage

                structured_llm = chat.with_structured_output(schema)
                if structured_llm is not None:
                    raw_res = structured_llm.invoke([
                        SystemMessage(content=sys_masked),
                        HumanMessage(content=usr_masked),
                    ])
                    parsed = raw_res if isinstance(raw_res, schema) else schema.model_validate(raw_res)
                    return LLMCallResult(
                        parsed=parsed,
                        model_used=name,
                        fallbacks_tried=fallbacks,
                        latency_s=round(time.perf_counter() - t0, 4),
                        used_structured_output=True,
                        repaired=False,
                    )
            except Exception as e:  # noqa: BLE001 - fall back to JSON-in-text on same model
                log.info("[llm] with_structured_output unavailable/failed for %r (%s); falling back to JSON", name, e)

        # 2. Fall back to JSON-in-text parsing + validation + 1 repair retry
        try:
            parsed, repaired = _invoke_text_with_repair(chat, schema, sys_masked, usr_masked, retries)
            return LLMCallResult(
                parsed=parsed,
                model_used=name,
                fallbacks_tried=fallbacks,
                latency_s=round(time.perf_counter() - t0, 4),
                used_structured_output=False,
                repaired=repaired,
            )
        except Exception as e:  # noqa: BLE001
            msg = f"[llm] call failed for {name!r}: {e}. Moving to next fallback."
            log.warning(msg)
            print(msg)
            fallbacks.append({"model": name, "stage": "invoke", "error": str(e)})

    return LLMCallResult(
        parsed=None,
        model_used=None,
        fallbacks_tried=fallbacks,
        latency_s=round(time.perf_counter() - t_total, 4),
    )


def call_json(llm, system: str, user: str, *, llm_model_str: str | None = None) -> dict | None:
    """Backward-compatible JSON dict helper."""
    t_retries = llm_max_retries()
    name = llm_model_str or model_name()
    candidates: list[tuple[str | None, Any]] = [(name, llm)] if llm is not None else [(m, None) for m in candidate_models()]
    for m_name, prebuilt in candidates:
        sys_masked = prepare_text_for_model(system, m_name)
        usr_masked = prepare_text_for_model(user, m_name)
        try:
            chat = prebuilt if prebuilt is not None else _init_chat_model(m_name)
        except Exception as e:  # noqa: BLE001
            print(f"[llm] could not create {m_name!r}: {e}. Moving to next fallback.")
            continue
        from langchain_core.messages import HumanMessage, SystemMessage

        msgs = [
            SystemMessage(content=sys_masked + "\nAnswer with one JSON object only."),
            HumanMessage(content=usr_masked),
        ]
        for _ in range(t_retries + 1):
            try:
                out = chat.invoke(msgs).content
                return _extract_json_dict(out)
            except Exception as e:  # noqa: BLE001
                print(f"[llm] call failed ({m_name}): {e}")
    return None
