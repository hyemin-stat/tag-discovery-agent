"""agent 의 tool 이 하는 실제 일. LangGraph tool 로 감싸는 것은 agent.py 가 한다.

analyze       실패 사례를 골라 하나씩 분석한다                       → 가설
consolidate   이번 바퀴의 가설을 묶는다                             → 전략
evaluate      전략마다 후보 프롬프트를 쓰고 채점한다                 → AUC 차이
combine       agent 가 고른 전략들을 한 프롬프트로 합쳐 채점한다     → AUC 차이
adopt         오른 후보를 새 best 로 삼고 다음 바퀴를 연다
open_text     요약만 보여 준 글의 원문을 연다

분석과 프롬프트 작성은 함수 안의 LLM 호출(steps.py)이 한다. 전략은 agent 가 고르지 않고 전부 채점한다
(효과를 미리 맞히는 것이 무작위보다 낫지 않았다).

함수마다 (agent 에게 돌려줄 결과, 호출 기록에 남길 한 줄 요약) 을 돌려준다. 잘못 부르면 결과에 error 를 담는다.
상태는 <run_dir>/state.json 에 저장한다.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import cache, devsets, fixed_eval, prompt_tools, steps, tag_llm, storage

MAX_ITER = 30              # 한 세션의 모델 호출 수 상한
MAX_ROUNDS = 3             # 한 세션의 바퀴 수 상한
MAX_ANALYZE = 3            # 한 바퀴의 실패 사례 분석 횟수 상한
MAX_COMBOS = 3             # 한 바퀴의 조합 후보 수 상한
SEED_OFFSET = 0            # 사례를 뽑는 seed 에 더하는 값 (다시 돌릴 때 다른 사례를 보게 한다)

VIEWS = ["tag_gap", "new_genre", "near_miss", "worst"]
MAX_CASES = 12             # 한 번에 분석하는 사례 수 상한
MAX_OPEN_CHARS = 20000     # open_text 가 돌려주는 글자 수 상한
WRITE_WORKERS = 3          # 후보 프롬프트를 동시에 쓰는 수

Result = tuple[dict, str]


# ---- LLM 단계의 지시문 ----

CASE_TASK = (
    "\n\n# Task\nAnalyze the ONE failure case in the material, following the instructions above. "
    "Record every relationship the product evidence supports, and every hypothesis as a concrete prompt change (`proposed_prompt_change`). "
    "Do not filter, rank, or predict the effect of hypotheses here, and do not drop one because it is seen in only this case: "
    "everything you record is passed to a later step that sees all cases, and effects are measured by evaluation, not estimated. "
    "An entry in `hypotheses` must propose a prompt change; observations about ranking, customer history or metadata "
    "that propose no change go in `observations_outside_tags`."
)
CANDIDATE_TASK = (
    "\n\n# Task\nWrite ONE candidate prompt: the current best prompt with only this hypothesis's single change applied. "
    "Do not add any other independent modification. "
    "Write general rules only: no product names, product codes, or phrases copied from the failure cases. "
    "Keep the '{products}' placeholder and the output JSON format instruction exactly as they are. "
    "Also choose the product codes to preview (the 'code' values in the cases)."
)
PREVIEW_TASK = (
    "\n\n# Task\nRead the preview and decide only whether the tags changed as the hypothesis intended "
    "(the intended representation change is visible, without unrelated damage to the tags). "
    "This is not a judgment of recommendation performance; performance is measured separately in the next step."
)
COMBINE_TASK = (
    "\n\n# Task\nWrite ONE prompt: the current best prompt extended with rules that implement ALL of the strategies in the material. "
    "Organize the rules as (1) rules for every product and (2) rules that apply only to certain kinds of products "
    "(the tag writer sees each product's genre, media format and age rating). Merge rules that say the same thing, including with rules "
    "already in the current best prompt, and resolve conflicts; do not drop a strategy. "
    "Write general rules only: no product names or product codes. "
    "Keep the '{products}' placeholder and the output JSON format instruction exactly as they are."
)


# ---- 상태 ----

@dataclass(frozen=True)
class Session:
    """세션 하나의 고정값.

    Attributes:
        run_dir: 기록 폴더.
        start_pid: 출발 프롬프트의 prompt_id.
        start_prompt: 출발 프롬프트 전문.
    """

    run_dir: Path
    start_pid: str
    start_prompt: str


def load(session: Session) -> dict:
    """세션 상태를 읽는다. 처음이면 출발 프롬프트로 새 상태를 만든다.

    상태의 칸
        round, best_pid, best_prompt, ref_pid(직전 best), start_pid
        cases, names, seen_targets     본 사례, 사례에 나온 상품 이름, 본 정답 상품
        analyses, strategies, cands    사례 분석, 전략, 후보(점수 포함)
        digest, history                지난 바퀴의 시도를 적은 글, 채택 기록
        calls, created_pids            tool 호출 기록, 새로 만든 prompt_id
        n_strat, n_combo, n_cons       전략 번호, 조합 번호, 묶기 호출 번호
    """
    file = session.run_dir / "state.json"
    if file.exists():
        return json.loads(file.read_text())
    return {
        "round": 1,
        "best_pid": session.start_pid, "best_prompt": session.start_prompt, "ref_pid": session.start_pid, "start_pid": session.start_pid,
        "digest": "",
        "cases": {}, "names": [], "analyses": [], "strategies": [], "cands": {}, "seen_targets": [],
        "n_strat": 0, "n_combo": 0, "n_cons": 0,
        "calls": [], "created_pids": [], "history": [],
    }


def save(session: Session, state: dict) -> None:
    """세션 상태를 저장한다."""
    session.run_dir.mkdir(parents=True, exist_ok=True)
    cache.write_json(session.run_dir / "state.json", state)


def _analyses_of_round(state: dict) -> list[dict]:
    return [a for a in state["analyses"] if a["round"] == state["round"]]


def _candidates_of_round(state: dict) -> list[dict]:
    return [c for c in state["cands"].values() if c["round"] == state["round"]]


def _count_hypotheses(analyses: list[dict]) -> int:
    return sum(len(a.get("hypotheses", [])) for a in analyses)


def is_improved(candidate: dict | None, state: dict) -> bool:
    """Complete paired evaluation with a strictly positive, unrounded 95% CI lower bound."""
    if not candidate or candidate.get("round") != state["round"] or candidate.get("status") != "evaluated":
        return False
    score = candidate.get("mini", {})
    values = [score.get(key) for key in ("diff", "lo", "hi")]
    return bool(score.get("complete") is True and score.get("n", 0) >= 2
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
                and score["diff"] > 0 and 0 < score["lo"] <= score["hi"])


# ---- 상태를 글로 ----

def _score_text(score: dict) -> str:
    """채점 결과 한 건. 예: +0.0069 [+0.0029, +0.0113], improved 54% / worsened 44% of 2887 customers"""
    return (f"{score['diff']:+.4f} [{score['lo']:+.4f}, {score['hi']:+.4f}], "
            f"improved {score['improved']:.0%} / worsened {score['worsened']:.0%} of {score['n']} customers")


def _outcome_text(candidate: dict) -> str:
    """후보의 점수, 또는 채점하지 못한 이유."""
    return _score_text(candidate["mini"]) if candidate["status"] == "evaluated" else f"not evaluated — {candidate['reason']}"


def board(state: dict) -> str:
    """현재 상태를 적은 글. agent 의 생각은 스텝 사이에 남지 않으므로 tool 결과마다 붙여 측정값을 다시 보여 준다."""
    analyses = _analyses_of_round(state)
    origin = f" (adopted this session; start was {state['start_pid']})" if state["history"] else " (the start prompt)"
    lines = [
        f"round {state['round']} of at most {MAX_ROUNDS} | current best {state['best_pid']}{origin}",
        f"this round: {len(analyses)} cases analysed, {_count_hypotheses(analyses)} hypotheses, {len(state['strategies'])} strategies",
    ]
    candidates = sorted(_candidates_of_round(state), key=lambda c: -c["mini"]["diff"] if "mini" in c else 9)
    if candidates:
        lines.append("candidates of this round (AUC difference against the current best, same customers and products):")
        lines += [f"  {c['id']}: {_outcome_text(c)} | {c['change'][:110]}" for c in candidates]
    if state["history"]:
        lines.append("adopted so far: " + "; ".join(f"round {h['round']} {h['id']} {h['diff']:+.4f}" for h in state["history"]))
    calls = ", ".join(f"{c['tool']}({c['args']})" for c in state["calls"][-12:])
    lines.append(f"calls so far: {calls or '(none)'}")
    return "\n".join(lines)


def _best_prompt_text(state: dict) -> str:
    return f"## Current best prompt (id {state['best_pid']})\n```\n{state['best_prompt']}\n```"


def state_text(session: Session) -> str:
    """system prompt 에 넣을 현재 상태: best 프롬프트 전문, 지난 시도, 상태 글."""
    state = load(session)
    return (f"{_best_prompt_text(state)}\n\n"
            f"## Earlier attempts with their scores\n{state['digest'] or '(none — this is the first session)'}\n\n"
            f"## State\n{board(state)}")


@storage.serialized(lambda session, *args, **kwargs: session.run_dir / ".state.lock")
def record(session: Session, tool: str, args: dict, summary: str) -> str:
    """tool 호출 한 건을 기록하고, 그 뒤의 상태 글을 돌려준다.

    Args:
        session: 세션.
        tool: tool 의 짧은 이름.
        args: agent 가 준 인자.
        summary: 결과 한 줄 요약.
    """
    state = load(session)
    given = ", ".join(f"{key}={str(value)[:60]}" for key, value in args.items() if value not in (None, ""))
    state["calls"].append({"tool": tool, "round": state["round"], "result": summary, "args": given})
    save(session, state)
    return board(state)


# ---- 1. 실패 사례 분석 ----

@storage.serialized(lambda session, *args, **kwargs: session.run_dir / ".state.lock")
def analyze(session: Session, view: str = "tag_gap", n_cases: int = 8, focus: str | None = None) -> Result:
    """현재 best 의 새 실패 사례를 골라 하나씩 분석한다.

    Args:
        session: 세션.
        view: 볼 실패 종류 (VIEWS, 뜻은 steps.load_cases).
        n_cases: 분석할 사례 수 (1~12).
        focus: 분석하는 LLM 에게 덧붙일 agent 의 지시.

    Returns:
        사례 id, 고른 과정, 가설 목록, 실패한 분석.
    """
    state = load(session)
    round_no = state["round"]
    if view not in VIEWS:
        return {"error": f"view must be one of {VIEWS}"}, "인자 오류"
    n_before = sum(c["tool"] == "analyze" and c["round"] == round_no for c in state["calls"])
    if n_before >= MAX_ANALYZE:
        return {"error": f"This round already analysed failures {MAX_ANALYZE} times. Consolidate and evaluate what you have."}, "상한 도달"

    n_cases = max(1, min(int(n_cases), MAX_CASES))
    seen_targets = set(state["seen_targets"])
    ref_pid = state["ref_pid"] if state["ref_pid"] != state["best_pid"] else None
    seed = 6 + round_no + 10 * n_before + SEED_OFFSET
    cases, names, selection = steps.load_cases(state["best_pid"], ref_pid, view, n_cases, seen_targets, seed)
    cases = [case for case in cases if case["target"] not in seen_targets][:n_cases]
    selections = [selection] if selection else []
    if not cases:
        error = f"No new failure case for view '{view}' (already seen targets are skipped). Try another view."
        return {"error": error, "selection": selections}, "새 사례 없음"

    for case in cases:
        case_id = f"R{round_no}/{case['id']}"
        case["id"] = f"{case_id}/b{n_before}" if case_id in state["cases"] else case_id

    guide = steps.guides()["case"] + CASE_TASK
    if focus:
        guide += f"\n\n# Additional guidance from the orchestrator for this analysis\n{focus}"

    def analyze_one(case: dict) -> dict:
        name = f"r{round_no}_case_{steps.file_name(case['id'])}"
        return steps.call(session.run_dir, name, guide, case["text"], steps.CASE_SCHEMA)

    session.run_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(steps.WORKERS) as pool:
        analyses = list(pool.map(analyze_one, cases))

    hypotheses, failed = [], []
    for case, analysis in zip(cases, analyses):
        state["seen_targets"].append(case["target"])
        if "_error" in analysis:
            failed.append({"case": case["id"], "error": analysis["_error"]})
            continue
        state["cases"][case["id"]] = {"text": case["text"], "target": case["target"], "view": view, "round": round_no}
        state["analyses"].append({"case": case["id"], "round": round_no, **analysis})
        for number, hypothesis in enumerate(analysis.get("hypotheses", []), 1):
            shown = {key: hypothesis[key] for key in ("mechanism", "proposed_prompt_change", "observed_evidence")}
            hypotheses.append({"ref": f"{case['id']}#{number}", **shown})
    state["names"] = sorted(set(state["names"]) | names)
    save(session, state)

    summary = f"view {view}: {len(cases) - len(failed)} cases analysed, {len(hypotheses)} hypotheses"
    if failed:
        summary += f", {len(failed)} analyses failed"
    result = {"cases": [case["id"] for case in cases], "selection": selections, "hypotheses": hypotheses, "failed_analyses": failed}
    return result, summary


# ---- 2. 가설 묶기 ----

@storage.serialized(lambda session, *args, **kwargs: session.run_dir / ".state.lock")
def consolidate(session: Session, guidance: str | None = None) -> Result:
    """이번 바퀴의 가설을 전략으로 묶는다. 다시 부르면 아직 채점하지 않은 전략을 새 전략으로 바꾼다.

    Args:
        session: 세션.
        guidance: 묶는 방법에 대한 agent 의 지시.

    Returns:
        새 전략, 넘기지 않은 가설, 어느 전략에도 들어가지 않은 가설.
    """
    state = load(session)
    analyses = _analyses_of_round(state)
    if not analyses:
        return {"error": "No case analysis in this round yet. Call _tpe2_analyze_failures first."}, "분석 없음"

    guide = steps.guides()["hyp"]
    if guidance:
        guide += f"\n\n# Additional guidance from the orchestrator for this consolidation\n{guidance}"
    state["n_cons"] += 1
    consolidated = steps.consolidate(session.run_dir, analyses, guide, f"r{state['round']}_hypotheses_{state['n_cons']}")
    strategies = consolidated.get("hypotheses")
    if not strategies:
        save(session, state)
        return {"error": consolidated.get("_error") or "no strategy was produced"}, "통합 실패"

    for number, strategy in enumerate(strategies, state["n_strat"] + 1):
        strategy["id"] = f"H{number}"
        strategy["round"] = state["round"]
    scored = [strategy for strategy in state["strategies"] if strategy["id"] in state["cands"]]
    state["n_strat"] += len(strategies)
    state["strategies"] = scored + strategies
    save(session, state)

    summary = f"{len(strategies)} strategies from {_count_hypotheses(analyses)} hypotheses"
    if scored:
        summary += f" ({len(scored)} already-scored strategies kept)"
    shown = ("id", "strategy", "mechanism", "single_prompt_change", "merged_from")
    result = {
        "strategies": [{key: strategy.get(key) for key in shown} for strategy in strategies],
        "not_forwarded": consolidated.get("not_forwarded") or [],
        "hypotheses_in_no_strategy": consolidated["unaccounted"],
    }
    return result, summary


# ---- 3. 후보 작성과 채점 ----

def _write_candidate(session: Session, state: dict, strategy: dict, guide: str, material: str, name: str,
                     max_tokens: int = steps.MAX_TOKENS) -> dict:
    """전략을 구현한 후보 프롬프트를 쓴다. 프롬프트 검사에 걸리면 이유를 알려 주고 한 번 다시 쓴다.

    Args:
        session: 세션.
        state: 세션 상태.
        strategy: 구현할 전략 (id, mechanism, single_prompt_change).
        guide: 작성 지침.
        material: 작성 재료.
        name: 호출 이름.
        max_tokens: 출력 한도.

    Returns:
        후보. status 가 candidate 면 채점할 수 있고, not_evaluated 면 reason 에 이유가 있다.
    """
    seen_names = {name.lower() for name in state["names"]}
    written, problems = {}, []
    for attempt in (1, 2):
        rejected = "\n\n# The previous prompt was rejected by the prompt check\n- " + "\n- ".join(problems) if problems else ""
        written = steps.call(session.run_dir, f"{name}_{attempt}", guide + rejected, material, steps.CAND_SCHEMA, max_tokens=max_tokens)
        problems = [written["_error"]] if "_error" in written else prompt_tools.check_prompt(written["prompt"], seen_names)
        if not problems:
            break

    prompt = written.get("prompt")
    candidate = {
        "id": strategy["id"],
        "round": state["round"],
        "change": strategy["single_prompt_change"],
        "mechanism": strategy["mechanism"],
        "rule_change": written.get("rule_change"),
        "prompt": prompt,
        "preview_codes": written.get("preview_product_codes") or [],
        "status": "candidate",
        "reason": "",
    }
    if problems:
        candidate |= {"status": "not_evaluated", "reason": "prompt check failed: " + "; ".join(problems)}
    elif prompt == state["best_prompt"] or prompt in {c.get("prompt") for c in state["cands"].values()}:
        candidate |= {"status": "not_evaluated", "reason": "same prompt as the current best or an existing candidate"}
    else:
        candidate |= {"prompt_id": tag_llm.prompt_id(prompt), "diff": prompt_tools.rule_diff(state["best_prompt"], prompt)}
    return candidate


def _add_preview(session: Session, state: dict, candidate: dict, strategy_text: str, guide: str, codes: list[str]) -> None:
    """상품 몇 개의 tag 를 미리 만들어, 의도대로 바뀌었는지 LLM 에게 읽힌다. 실패해도 채점은 한다."""
    try:
        candidate["preview"] = steps.preview(candidate["prompt"], codes, state["best_pid"])
    except Exception as error:  # noqa: BLE001
        candidate |= {"preview": "", "preview_error": f"{type(error).__name__}: {error}"}
    if candidate["preview"]:
        material = (f"## Hypothesis\n{strategy_text}\n\n## Changed rules (- removed, + added)\n{candidate['diff']}\n\n"
                    f"## Preview\n{candidate['preview']}")
        name = f"r{state['round']}_preview_{candidate['id']}"
        candidate["preview_check"] = steps.call(session.run_dir, name, guide + PREVIEW_TASK, material, steps.PREVIEW_SCHEMA)


def _score_candidate(session: Session, state: dict, candidate: dict) -> None:
    """후보를 현재 best 와 같은 고객, 같은 상품에서 비교하고 상태에 적는다."""
    try:
        candidate["mini"] = fixed_eval.compare(candidate["prompt"], state["best_prompt"])
        candidate["status"] = "evaluated"
    except (tag_llm.TagAuthenticationError, fixed_eval.ReferenceEvaluationError):
        raise
    except Exception as error:  # noqa: BLE001
        candidate.pop("mini", None)
        candidate |= {"status": "not_evaluated", "reason": f"evaluation error: {type(error).__name__}: {error}"}
        if isinstance(error, tag_llm.IncompleteTagsError):
            candidate["coverage"] = error.details
    state["cands"][candidate["id"]] = candidate
    if candidate["prompt_id"] not in state["created_pids"]:
        state["created_pids"].append(candidate["prompt_id"])
    save(session, state)


def _candidate_view(candidate: dict) -> dict:
    """agent 에게 보여 줄 후보의 요약 (프롬프트 전문은 _tpe2_open 으로 연다)."""
    return {
        "id": candidate["id"],
        "status": candidate["status"],
        "reason": candidate["reason"],
        "changed_rules": candidate.get("diff"),
        "preview_check": candidate.get("preview_check"),
        "coverage": candidate.get("coverage"),
        "score": _score_text(candidate["mini"]) if candidate["status"] == "evaluated" else None,
    }


@storage.serialized(lambda session, *args, **kwargs: session.run_dir / ".state.lock")
def evaluate(session: Session) -> Result:
    """아직 채점하지 않은 전략마다 후보 프롬프트를 쓰고, 검사하고, 미리 보고, 채점한다.

    Returns:
        후보마다 바뀐 규칙, 미리 보기 판독, 점수.
    """
    state = load(session)
    waiting = [strategy for strategy in state["strategies"] if strategy["id"] not in state["cands"]]
    if not waiting:
        return {"error": "No unevaluated strategy. Consolidate first, or combine / adopt / finish."}, "채점할 전략 없음"
    guide = steps.guides()["cand"]

    def write(strategy: dict) -> dict:
        cases = [state["cases"][case_id] for case_id in strategy["supporting_cases"] if case_id in state["cases"]][:3]
        strategy_text = json.dumps({key: value for key, value in strategy.items() if key != "round"}, ensure_ascii=False, indent=1)
        material = (f"## Hypothesis\n{strategy_text}\n\n{_best_prompt_text(state)}\n\n"
                    f"## Earlier attempts with their scores\n{state['digest'] or '(none)'}\n\n"
                    "## Supporting failure cases\n" + "\n\n".join(case["text"] for case in cases))
        name = f"r{state['round']}_candidate_{strategy['id']}"
        candidate = _write_candidate(session, state, strategy, guide + CANDIDATE_TASK, material, name)
        if candidate["status"] == "candidate":
            codes = candidate["preview_codes"] or [case["target"] for case in cases]
            _add_preview(session, state, candidate, strategy_text, guide, codes)
        return candidate

    with ThreadPoolExecutor(WRITE_WORKERS) as pool:
        candidates = list(pool.map(write, waiting))

    first_with = {}                                          # prompt_id → 그 프롬프트를 처음 쓴 후보
    for candidate in candidates:
        if candidate["status"] == "candidate":
            first = first_with.setdefault(candidate["prompt_id"], candidate["id"])
            if first != candidate["id"]:
                candidate |= {"status": "not_evaluated", "reason": f"same prompt as {first}"}
    for candidate in candidates:
        if candidate["status"] == "candidate":
            _score_candidate(session, state, candidate)
        else:
            state["cands"][candidate["id"]] = candidate
    save(session, state)

    n_scored = sum(candidate["status"] == "evaluated" for candidate in candidates)
    n_improved = sum(is_improved(candidate, state) for candidate in candidates)
    summary = f"{n_scored} of {len(candidates)} strategies scored, {n_improved} above the current best"
    return {"candidates": [_candidate_view(candidate) for candidate in candidates]}, summary


# ---- 4. 조합 ----

@storage.serialized(lambda session, *args, **kwargs: session.run_dir / ".state.lock")
def combine(session: Session, strategy_ids: list[str]) -> Result:
    """agent 가 고른 전략들을 한 프롬프트로 합쳐 같은 방법으로 채점한다.

    Args:
        session: 세션.
        strategy_ids: 합칠 전략 id (이번 바퀴에서 후보 프롬프트를 쓴 H… 둘 이상).

    Returns:
        조합 후보의 바뀐 규칙과 점수.
    """
    state = load(session)
    candidates = {c["id"]: c for c in _candidates_of_round(state)}
    ids = dict.fromkeys(str(x).strip() for x in strategy_ids)
    members = [candidates[i] for i in ids if i.startswith("H") and i in candidates and candidates[i].get("prompt")]
    if len(members) < 2:
        return {"error": "Give at least two strategy ids (H…) of this round that have a candidate prompt."}, "인자 오류"
    if sum(i.startswith("C") for i in candidates) >= MAX_COMBOS:
        return {"error": f"This round already has {MAX_COMBOS} combinations. Adopt the best candidate or finish."}, "상한 도달"

    member_ids = [member["id"] for member in members]
    state["n_combo"] += 1
    combination = {
        "id": f"C{state['n_combo']}",
        "mechanism": "combination",
        "single_prompt_change": f"{len(members)} strategies combined ({', '.join(member_ids)})",
    }
    material = (f"{_best_prompt_text(state)}\n\n## Strategies to implement ({len(members)})\n"
                + "\n".join(f"- [{member['id']}] {member['change']}" for member in members))
    name = f"r{state['round']}_combo_{combination['id']}"
    guide = steps.guides()["cand"] + COMBINE_TASK
    candidate = _write_candidate(session, state, combination, guide, material, name, max_tokens=steps.MAX_TOKENS_HYP)
    candidate["members"] = member_ids
    if candidate["status"] == "candidate":
        _score_candidate(session, state, candidate)
    else:
        state["cands"][candidate["id"]] = candidate
        save(session, state)

    outcome = _score_text(candidate["mini"]) if candidate["status"] == "evaluated" else candidate["reason"]
    return {"candidate": _candidate_view(candidate)}, f"{candidate['id']} = {' + '.join(member_ids)}: {outcome}"


# ---- 5. 채택 ----

@storage.serialized(lambda session, *args, **kwargs: session.run_dir / ".state.lock")
def adopt(session: Session, candidate_id: str) -> Result:
    """현재 best 보다 높게 나온 후보를 새 best 로 삼고 다음 바퀴를 연다.

    Args:
        session: 세션.
        candidate_id: 이번 바퀴에서 채점한 후보 id.

    Returns:
        새 best 를 알리는 글.
    """
    state = load(session)
    round_no = state["round"]
    candidate = state["cands"].get(str(candidate_id).strip())
    if not candidate or candidate["round"] != round_no or candidate["status"] != "evaluated":
        return {"error": "Give the id of a candidate of this round that was scored."}, "인자 오류"
    cid, score = candidate["id"], candidate["mini"]
    if not is_improved(candidate, state):
        return {"error": f"{cid} is not above the current best ({score['diff']:+.4f}). "
                         "Only a complete evaluation with a 95% CI lower bound strictly above zero can be adopted."}, "채택 불가"
    if round_no >= MAX_ROUNDS:
        return {"error": f"This session is limited to {MAX_ROUNDS} rounds. Finish with this candidate as `final`."}, "바퀴 상한"

    devsets.ensure_ranked(candidate["prompt_id"])
    attempts = []
    for c in _candidates_of_round(state):
        outcome = f"{c['mini']['diff']:+.4f}" if "mini" in c else f"not measured: {c['reason'][:80]}"
        attempts.append(f"- [{outcome}] {c['id']}: {c['change']}")
    state["digest"] += (f"\n### Round {round_no} (differences are against that round's best, {state['best_pid']})\n"
                        + "\n".join(attempts) + f"\nResult: {cid} adopted ({score['diff']:+.4f})\n")
    state["history"].append({"round": round_no, "id": cid, "prompt_id": candidate["prompt_id"], "diff": score["diff"],
                             "lo": score["lo"], "hi": score["hi"], "from_pid": state["best_pid"]})
    state["ref_pid"] = state["best_pid"]
    state["best_pid"], state["best_prompt"] = candidate["prompt_id"], candidate["prompt"]
    state["round"] = round_no + 1
    save(session, state)

    message = (f"{cid} is now the current best ({candidate['prompt_id']}). Round {round_no + 1} is open: "
               "failure cases now come from this prompt's recommendations.")
    return {"message": message}, f"{cid} 채택 → {round_no + 1}바퀴"


# ---- 6. 원문 열기 ----

def open_text(session: Session, kind: str, id: str = "") -> Result:
    """다른 tool 이 요약만 돌려준 글의 원문을 연다.

    Args:
        session: 세션.
        kind: case, analysis, candidate_prompt, preview, best_prompt 중 하나.
        id: 사례 id 또는 후보 id (best_prompt 는 비운다).

    Returns:
        원문 (MAX_OPEN_CHARS 글자까지).
    """
    state, id = load(session), str(id).strip()
    text = None
    if kind == "best_prompt":
        text = state["best_prompt"]
    elif kind == "case":
        text = state["cases"].get(id, {}).get("text")
    elif kind == "analysis":
        analysis = next((a for a in state["analyses"] if a["case"] == id), None)
        text = json.dumps(analysis, ensure_ascii=False, indent=1) if analysis else None
    elif kind == "candidate_prompt":
        text = state["cands"].get(id, {}).get("prompt")
    elif kind == "preview":
        text = state["cands"].get(id, {}).get("preview")
    if not text:
        return {"error": "kind = case | analysis (id = case id) | candidate_prompt | preview (id = candidate id) | best_prompt"}, "인자 오류"
    return {"text": text[:MAX_OPEN_CHARS]}, f"{kind} {id}".strip()
