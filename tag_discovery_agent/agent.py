"""조율 agent (LangGraph).

LLM 이 tool 6개로 실패 사례 분석 → 가설 묶기 → 채점 → 조합 → 채택을 스스로 진행한다.
어떤 실패를 볼지, 무엇을 합칠지, 언제 멈출지를 측정값을 보고 정한다. tool 의 실제 일은 agent_tools.py 가 한다.

system prompt   ROLE + skills/tag-discovery-orchestration/SKILL.md + 현재 상태
최종 답         {"final": 후보 id 또는 "best", "note": …}. 그대로 믿지 않고 코드가 점수를 확인한다 (resolve)

환경 변수
    TAG_AGENT_MODEL        agent 모델 이름 (기본 = 분석 모델)
    TAG_AGENT_URL          agent 모델 서버의 chat completions 주소 (기본 = TAG_LLM_URL)
    TAG_AGENT_MAX_TOKENS   한 스텝의 출력 한도 (기본 16000)
    TAG_LOCAL_API_KEY      서버가 key 를 요구할 때

실행: scripts/run_agent.py
"""
# from __future__ import annotations 를 쓰지 않는다. LangChain 이 tool 인자의 타입 주석을 실제 타입으로 읽는다.
import json
import os
import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pydantic import Field

from . import agent_tools, cache, fixed_eval, steps, tag_llm, tracing, storage
from .agent_tools import Session

SKILL_FILE = Path(__file__).parent / "skills" / "tag-discovery-orchestration" / "SKILL.md"
AGENT_URL = os.environ.get("TAG_AGENT_URL", tag_llm.LOCAL_URL)
MAX_TOKENS = int(os.environ.get("TAG_AGENT_MAX_TOKENS", 16000))
DEFAULT_MESSAGE = ("Improve the tag-writing prompt. Start from the failure cases of the current best prompt. "
                   "If nothing scores above the current best, finish with \"best\".")

ROLE = """You are a researcher improving the LLM prompt that writes product tags for a movie and TV recommender.
Your objective is a tag-writing prompt whose tags achieve a higher recommendation score than the current one.

The recommender embeds each product's tags and metadata, averages them into a product vector, and recommends the products closest
in meaning to the average of the products a customer already bought. The score is, per customer, the share of other products that
rank below the product the customer bought but was randomly held out from their history (AUC), averaged over customers.

You work through tools. Analysts behind the tools read the failure cases and write the candidate prompts; you decide what they look
at, how findings are grouped, what is combined, and when to stop. Every claim about what works must come from a measured score in a
tool result.

## Start
Follow the `Tag Prompt Orchestration` instructions below.

## Rules
- Do not predict which strategy will work; every strategy is scored.
- Do not call a tool again with the same arguments.
- Call one tool at a time.
- Keep each reasoning step short: decide the next action from the latest tool result and its `state`.
- Adopt or select a final candidate only after complete evaluation with a 95% confidence interval entirely above zero.

## When you finish
Output one JSON object and nothing else:
```json
{"final": "id of a scored candidate of this round, or \\"best\\"", "note": "3-6 sentences in Korean, numbers only from tool results"}
```
"""


def system_prompt(session: Session) -> str:
    """역할, 지침, 현재 상태(best 프롬프트 전문 포함)를 이어 붙인다."""
    skill = SKILL_FILE.read_text().split("---", 2)[2].strip()          # 머리말(--- 사이의 이름과 설명)은 뺀다
    return f"{ROLE}\n{skill}\n\n<current_state>\n{agent_tools.state_text(session)}\n</current_state>\n"


# ---- tool ----
# 함수의 docstring 과 Field 설명은 agent 가 그대로 읽는다. reason 은 왜 부르는지 적게 하는 칸이고 코드에서는 쓰지 않는다.

REASON = Field(description="One sentence: why you call this tool now (the question you want answered).")


def _run_tool(runtime: ToolRuntime, name: str, function: Callable, **args) -> str:
    """tool 하나를 실행하고 agent 에게 돌려줄 JSON 글을 만든다.

    Args:
        runtime: LangGraph 가 넣어 주는 실행 정보 (context = Session, state = 지금까지의 메시지).
        name: 호출 기록에 쓰는 짧은 이름.
        function: 실제 일을 하는 agent_tools 의 함수.
        **args: agent 가 준 인자.

    Returns:
        결과에 현재 상태(state)를 붙인 글. 남은 스텝이 적으면 steps_left 로 알린다.
    """
    session = runtime.context
    event_file = session.run_dir / "tool_events" / f"{uuid.uuid4().hex}.json"
    event = {"name": name, "args": args, "status": "running"}
    cache.write_json(event_file, event)
    with storage.file_lock(session.run_dir / ".state.lock"):
        try:
            result, summary = function(session, **args)
            result = {**result, "state": agent_tools.record(session, name, args, summary)}
            cache.write_json(event_file, {**event, "status": "completed", "result": result})
        except Exception as error:  # noqa: BLE001
            cache.write_json(event_file, {**event, "status": "failed", "error": f"{type(error).__name__}: {error}"})
            if isinstance(error, (tag_llm.TagAuthenticationError, fixed_eval.ReferenceEvaluationError)):
                raise
            result = {"error": f"{type(error).__name__}: {error}",
                      "comment": "Fix the arguments and call again, or continue with the results so far."}
    steps_left = agent_tools.MAX_ITER - sum(isinstance(message, AIMessage) for message in runtime.state["messages"])
    if steps_left <= 4:
        result["steps_left"] = f"{max(steps_left, 0)} reasoning steps left. Stop investigating and output the final JSON now."
    return json.dumps(result, ensure_ascii=False)


@tool("_tpe2_analyze_failures")
def tool_analyze(
    runtime: ToolRuntime,
    view: Annotated[str, Field(description=(
        "which failures to look at: tag_gap = the target lost to the top competitor mainly on the tag part of the score / "
        "new_genre = the target's genre is one the customer never bought before (cross-genre failure) / "
        "near_miss = the target ranked just outside the top 100 / worst = worst-ranked and most-missed groups"))] = "tag_gap",
    n_cases: Annotated[int, Field(description="number of failure cases to analyse (1-12). One analyst call per case.")] = 8,
    focus: Annotated[str | None, Field(description="optional guidance passed to the analyst of every case in this call (what to look at, in your words)")] = None,
    reason: Annotated[str, REASON] = "",
) -> str:
    """Pick new failure cases of the current best prompt and have each one analysed by a separate analyst call that reads the full case
    (target, competitors, purchase history, co-purchased products) with the analysis guidelines. Returns every hypothesis the analysts wrote
    (mechanism, proposed prompt change, observed evidence). Cases already analysed are never returned again."""
    return _run_tool(runtime, "analyze", agent_tools.analyze, view=view, n_cases=n_cases, focus=focus)


@tool("_tpe2_consolidate")
def tool_consolidate(
    runtime: ToolRuntime,
    guidance: Annotated[str | None, Field(description="optional guidance for how to group the hypotheses into strategies (for example which ones to keep apart)")] = None,
    reason: Annotated[str, REASON] = "",
) -> str:
    """Group all hypotheses of this round into prompt-improvement strategies (one coherent prompt change each). Calling it again replaces the
    strategies that were not scored yet. Returns the strategies and the hypotheses that were not forwarded."""
    return _run_tool(runtime, "consolidate", agent_tools.consolidate, guidance=guidance)


@tool("_tpe2_evaluate_strategies")
def tool_evaluate(runtime: ToolRuntime, reason: Annotated[str, REASON] = "") -> str:
    """For EVERY strategy not scored yet: write one candidate prompt (current best + that single change), run the prompt check, preview its tags,
    and measure it against the current best on the same customers and products (per-customer AUC, paired). Takes 15-30 minutes.
    Returns for each candidate the changed rules, the preview reading and the measured difference."""
    return _run_tool(runtime, "evaluate", agent_tools.evaluate)


@tool("_tpe2_combine")
def tool_combine(
    runtime: ToolRuntime,
    strategy_ids: Annotated[list[str], Field(description="ids (H…) of scored strategies of this round to merge into one prompt (at least two)")],
    reason: Annotated[str, REASON] = "",
) -> str:
    """Write one prompt that implements all the given strategies on top of the current best, and measure it the same way.
    A combination is a new candidate: strategies that each scored above the best do not necessarily score above it together."""
    return _run_tool(runtime, "combine", agent_tools.combine, strategy_ids=strategy_ids)


@tool("_tpe2_adopt")
def tool_adopt(
    runtime: ToolRuntime,
    candidate_id: Annotated[str, Field(description="id (H… or C…) of a scored candidate of this round whose complete evaluation has a 95% CI lower bound strictly above zero")],
    reason: Annotated[str, REASON] = "",
) -> str:
    """Make a candidate the new current best and open the next round, so that failure cases come from the new prompt's recommendations.
    Only needed to continue; to stop, output the final JSON instead."""
    return _run_tool(runtime, "adopt", agent_tools.adopt, candidate_id=candidate_id)


@tool("_tpe2_open")
def tool_open(
    runtime: ToolRuntime,
    kind: Annotated[str, Field(description="case | analysis | candidate_prompt | preview | best_prompt")],
    id: Annotated[str, Field(description="case id (for case, analysis) or candidate id (for candidate_prompt, preview); empty for best_prompt")] = "",
    reason: Annotated[str, REASON] = "",
) -> str:
    """Open a full text that the other tools only summarise: a failure case, its full analysis, a candidate's full prompt or tag preview, or the current best prompt."""
    return _run_tool(runtime, "open", agent_tools.open_text, kind=kind, id=id)


TOOLS = [tool_analyze, tool_consolidate, tool_evaluate, tool_combine, tool_adopt, tool_open]


# ---- 세션 ----

def make_model() -> ChatOpenAI:
    """agent 가 쓸 chat 모델 (OpenAI 호환 서버)."""
    return ChatOpenAI(
        model=os.environ.get("TAG_AGENT_MODEL") or tag_llm.LOCAL_MODEL,
        base_url=AGENT_URL.rsplit("/chat/completions", 1)[0],
        api_key=os.environ.get("TAG_LOCAL_API_KEY") or "EMPTY",        # key 를 요구하지 않는 서버에는 아무 값이나 보낸다
        max_tokens=MAX_TOKENS,
        temperature=steps.TEMPERATURE,
        frequency_penalty=0,                                           # 0.1 만 줘도 긴 생각이 무너졌다
        timeout=1800,
        max_retries=2,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )


def build_graph(session: Session):
    """세션 하나를 돌 agent 그래프를 만든다."""
    return create_agent(
        make_model(),
        TOOLS,
        system_prompt=system_prompt(session),
        context_schema=Session,
        middleware=[ModelCallLimitMiddleware(run_limit=agent_tools.MAX_ITER, exit_behavior="end")],
        name="tag_discovery_agent",
    )


def _message_text(message) -> str:
    """메시지의 본문. 본문이 조각 목록이면 글 조각만 이어 붙인다."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(part if isinstance(part, str) else part.get("text", "") for part in content)


def _final_text(answers: list[AIMessage]) -> str:
    """최종 답이 든 글. JSON 을 낸 뒤 맺음말을 더 쓰는 일이 있어, "final" 이 든 마지막 글을 찾는다."""
    texts = [_message_text(message) for message in answers]
    return next((text for text in reversed(texts) if '"final"' in text), texts[-1] if texts else "")


def resolve(text: str, session: Session) -> dict:
    """agent 의 최종 답을 최종 프롬프트로 바꾼다.

    이번 바퀴에서 현재 best 보다 높게 나온 후보를 냈을 때만 그 후보를 쓰고, 아니면 현재 best 를 쓴다.

    Args:
        text: agent 가 마지막에 낸 글.
        session: 세션.

    Returns:
        answer(읽은 JSON), parsed, final_id, final_pid, final_prompt, final_score,
        rejected_final(받아들이지 않은 id), history, start_pid.
    """
    state = agent_tools.load(session)
    found = re.search(r"\{.*\}", text, re.S)
    try:
        answer = json.loads(found.group(0)) if found else {}
    except json.JSONDecodeError:
        answer = {}

    if not isinstance(answer, dict):
        answer = {}
    final = answer.get("final")
    candidate = state["cands"].get(str(final).strip())
    if agent_tools.is_improved(candidate, state):
        chosen = {"final_id": candidate["id"], "final_pid": candidate["prompt_id"], "final_prompt": candidate["prompt"],
                  "final_score": candidate["mini"], "rejected_final": None}
    else:
        chosen = {"final_id": "best", "final_pid": state["best_pid"], "final_prompt": state["best_prompt"],
                  "final_score": None, "rejected_final": final if final != "best" else None}
    return {"answer": answer, "parsed": isinstance(final, str) and bool(final.strip()), **chosen, "history": state["history"], "start_pid": state["start_pid"]}


@storage.serialized(lambda session, user_message=None: session.run_dir / ".run.lock", blocking=False)
def run_session(session: Session, user_message: str | None = None) -> dict:
    """Persist every completed graph step; retain messages and tool calls on errors."""
    error, messages = None, []
    progress = session.run_dir / "progress.json"
    cache.write_json(progress, {"status": "starting", "messages": [], "user_message": user_message or DEFAULT_MESSAGE})
    try:
        tracing.instrument_langchain()
        graph = build_graph(session)
        for snapshot in graph.stream(
            {"messages": [{"role": "user", "content": user_message or DEFAULT_MESSAGE}]},
            context=session,
            config={"recursion_limit": 2 * agent_tools.MAX_ITER + 10},
            stream_mode="values",
        ):
            messages = snapshot.get("messages", messages)
            cache.write_json(progress, {"status": "running",
                                        "messages": [message.model_dump(mode="json") for message in messages]})
    except (Exception, KeyboardInterrupt) as exception:  # retain progress, including interrupted runs
        error = f"{type(exception).__name__}: {exception}"
    finally:
        tracing.flush()

    answers = [message for message in messages if isinstance(message, AIMessage)]
    chosen = resolve(_final_text(answers), session)
    if error is None and not chosen["parsed"]:
        error = "Agent stopped without a valid final JSON object"
    result = {
        "error": error,
        "iter_cnt": len(answers),
        "tool_calls": [{"name": call["name"], "args": call["args"]} for message in answers for call in message.tool_calls],
        "messages": [message.model_dump(mode="json") for message in messages],
        **chosen,
    }
    cache.write_json(progress, {"status": "failed" if error else "completed", **result})
    return result
