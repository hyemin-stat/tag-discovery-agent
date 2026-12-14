"""선택 사항: LLM 호출을 Arize Phoenix 로 보낸다.

PHOENIX_ENDPOINT(예: http://localhost:6006)가 있고 arize-phoenix-otel 이 설치돼 있을 때만 켜진다.
꺼져 있으면 이 파일의 함수는 아무 일도 하지 않는다. 기록하다 오류가 나도 실험은 계속한다.
"""
from __future__ import annotations

import json
import os

_STATE = {"tried": False, "provider": None}


def provider():
    """Phoenix 연결을 처음 한 번만 만든다. 꺼져 있으면 None."""
    if _STATE["tried"]:
        return _STATE["provider"]
    _STATE["tried"] = True
    endpoint = os.environ.get("PHOENIX_ENDPOINT")
    if not endpoint:
        return None
    try:
        from phoenix.otel import register
        _STATE["provider"] = register(
            project_name=os.environ.get("PHOENIX_PROJECT", "tag-discovery-agent"),
            endpoint=endpoint.rstrip("/") + "/v1/traces",
            set_global_tracer_provider=False,
        )
    except Exception:  # noqa: BLE001
        _STATE["provider"] = None
    return _STATE["provider"]


def flush() -> None:
    """쌓인 기록을 바로 보낸다."""
    if _STATE["provider"] is None:
        return
    try:
        _STATE["provider"].force_flush()
    except Exception:  # noqa: BLE001
        pass


def instrument_langchain() -> None:
    """agent 의 모델·tool 호출도 Phoenix 로 보낸다."""
    if provider() is None:
        return
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor
        LangChainInstrumentor().instrument(tracer_provider=provider())
    except Exception:  # noqa: BLE001
        pass


def start_llm_span(name: str, model: str, user: str):
    """LLM 호출 1번의 기록을 연다. 꺼져 있으면 None."""
    if provider() is None:
        return None
    try:
        span = provider().get_tracer("tag_discovery_agent").start_span(name)
        span.set_attributes({
            "openinference.span.kind": "LLM",
            "input.value": user,
            "llm.model_name": model,
            "llm.input_messages.0.message.role": "user",
            "llm.input_messages.0.message.content": user,
        })
        return span
    except Exception:  # noqa: BLE001
        return None


def end_llm_span(span, thinking: str, output: dict, usage: dict | None) -> None:
    """LLM 호출의 생각, 출력, 토큰 수를 적고 기록을 닫는다."""
    if span is None:
        return
    try:
        text = json.dumps(output, ensure_ascii=False, indent=1)
        span.set_attributes({
            "output.value": text,
            "llm.output_messages.0.message.role": "assistant",
            "llm.output_messages.0.message.content": f"[thinking]\n{thinking}\n\n[output]\n{text}",
            "llm.token_count.prompt": (usage or {}).get("prompt_tokens", 0),
            "llm.token_count.completion": (usage or {}).get("completion_tokens", 0),
        })
        span.end()
        flush()
    except Exception:  # noqa: BLE001
        pass
