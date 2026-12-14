"""조율 Agent 세션을 1회 돈다 (LangGraph). 출발 프롬프트는 v0 이다.

실행: python scripts/run_agent.py <run_id> [옵션]   (옵션 설명은 --help)

기록은 <TDA_OUT_DIR>/tag_llm/cache_v2/agent/<run_id>/ 에 남는다. 이미 있는 run_id 로는 돌지 않는다.
  state.json     사례·전략·후보·점수
  session.json   Agent 의 전체 대화, 최종 결과, 실행 설정
  progress.json  완료된 그래프 단계마다 저장한 메시지 (오류 시에도 보존)
  tool_events/  tool 호출 시작·완료·오류 기록
  그 밖의 파일   tool 안에서 부른 LLM 의 기록
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from tag_discovery_agent import agent, agent_tools, cache, devsets, steps, tag_llm, storage

SUMMARY_KEYS = ("error", "iter_cnt", "parsed", "final_id", "final_pid", "final_score", "rejected_final", "history", "minutes", "settings")


def parse_args() -> argparse.Namespace:
    """명령줄 인자를 읽는다."""
    parser = argparse.ArgumentParser(description="조율 Agent 세션을 1회 돈다.")
    parser.add_argument("run_id", help="기록 폴더 이름")
    parser.add_argument("--start", type=Path, help="출발 프롬프트 파일 (없으면 v0)")
    parser.add_argument("--rounds", type=int, default=agent_tools.MAX_ROUNDS, help="최대 바퀴 수 (기본 %(default)s)")
    parser.add_argument("--analyze", type=int, default=agent_tools.MAX_ANALYZE, help="바퀴당 실패 사례 분석 횟수 상한 (기본 %(default)s)")
    parser.add_argument("--combos", type=int, default=agent_tools.MAX_COMBOS, help="바퀴당 조합 후보 수 상한 (기본 %(default)s)")
    parser.add_argument("--seed-offset", type=int, default=0, help="실패 사례를 뽑는 seed 에 더하는 값. 다시 돌릴 때 다른 사례를 보게 한다 (기본 %(default)s)")
    parser.add_argument("--message", help="Agent 에게 주는 첫 문장 (없으면 기본 문장)")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        parser.error("run_id must be a single directory name starting with a letter or digit")
    if args.rounds < 1 or args.analyze < 1 or args.combos < 0:
        parser.error("rounds/analyze must be positive; combos must be non-negative")
    return args


def apply_limits(args: argparse.Namespace) -> None:
    """세션 상한과 seed 보정값을 tool 모듈에 넣는다."""
    agent_tools.MAX_ROUNDS = args.rounds
    agent_tools.MAX_ANALYZE = args.analyze
    agent_tools.MAX_COMBOS = args.combos
    agent_tools.SEED_OFFSET = args.seed_offset


def prepare_start(start_file: Path | None) -> tuple[str, str]:
    """출발 프롬프트를 저장하고, 분석용 고객에서 순위표를 준비한다.

    순위표가 없으면 tag 를 만들어 평가하고, 있으면 그대로 쓴다. Agent 는 이 순위표에서 실패 사례를 뽑는다.

    Returns:
        (프롬프트, prompt_id).
    """
    prompt = start_file.read_text() if start_file else tag_llm.PROMPT_V0
    prompt_id = tag_llm.prompt_id(prompt)
    folder = tag_llm.root() / prompt_id
    folder.mkdir(parents=True, exist_ok=True)
    storage.write_text(folder / "prompt.txt", prompt)
    devsets.ensure_ranked(prompt_id)
    return prompt, prompt_id


def describe_settings(args: argparse.Namespace) -> dict:
    """session.json 에 남길 모델 이름과 실행 설정."""
    return {
        "agent_model": os.environ.get("TAG_AGENT_MODEL") or tag_llm.LOCAL_MODEL,
        "analysis_model": tag_llm.LOCAL_MODEL,
        "tag_model": tag_llm.LLM_MODEL,
        "rounds": args.rounds,
        "analyze": args.analyze,
        "combos": args.combos,
        "seed_offset": args.seed_offset,
        "local_temperature": steps.TEMPERATURE,
    }


def print_summary(result: dict, run_dir: Path) -> None:
    """최종 결과와 tool 호출 순서를 출력한다."""
    summary = {key: result.get(key) for key in SUMMARY_KEYS}
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print("tool 호출:")
    for call in result["tool_calls"]:
        print(" ", call["name"], json.dumps(call["args"], ensure_ascii=False)[:200])
    print("note:", (result.get("answer") or {}).get("note"))
    print("기록:", run_dir)


def main() -> None:
    """세션 1회를 돌고 결과를 저장·출력한다."""
    args = parse_args()
    run_dir = tag_llm.root() / "agent" / args.run_id
    # Atomic directory reservation prevents two processes from claiming the same run_id.
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        sys.exit(f"{run_dir} 가 이미 있다. 다른 run_id 를 줄 것")

    apply_limits(args)
    started = time.time()
    settings = describe_settings(args)
    cache.write_json(run_dir / "session.json", {"status": "preparing", "settings": settings})
    try:
        prompt, prompt_id = prepare_start(args.start)
        session = agent_tools.Session(run_dir=run_dir, start_pid=prompt_id, start_prompt=prompt)
        result = agent.run_session(session, user_message=args.message)
    except (Exception, KeyboardInterrupt) as error:
        result = {"error": f"{type(error).__name__}: {error}", "tool_calls": [], "answer": None}
    result["minutes"] = round((time.time() - started) / 60, 1)
    result["settings"] = settings
    result["status"] = "failed" if result.get("error") else "completed"
    cache.write_json(run_dir / "session.json", result)
    print_summary(result, run_dir)
    if result.get("error"):
        sys.exit(1)


if __name__ == "__main__":
    main()
