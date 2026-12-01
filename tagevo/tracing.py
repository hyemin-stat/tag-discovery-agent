"""선택 사항: 단계와 LLM 호출을 Arize Phoenix 로 보낸다.

PHOENIX_ENDPOINT (예: http://localhost:6006) 가 있고 arize-phoenix-otel 이 설치돼 있을 때만 켜진다.
없으면 provider() 가 None 을 돌려주고, 호출하는 쪽은 기록 없이 그대로 진행한다.
"""
from __future__ import annotations

import os

_STATE = {"tried": False, "provider": None}


def provider():
    if _STATE["tried"]:
        return _STATE["provider"]
    _STATE["tried"] = True
    endpoint = os.environ.get("PHOENIX_ENDPOINT")
    if not endpoint:
        return None
    try:
        from phoenix.otel import register
        _STATE["provider"] = register(project_name=os.environ.get("PHOENIX_PROJECT", "tagevo"),
                                      endpoint=endpoint.rstrip("/") + "/v1/traces", set_global_tracer_provider=False)
    except Exception:  # noqa: BLE001
        _STATE["provider"] = None
    return _STATE["provider"]


def flush() -> None:
    p = _STATE["provider"]
    if p is None:
        return
    try:
        p.force_flush()
    except Exception:  # noqa: BLE001
        pass
