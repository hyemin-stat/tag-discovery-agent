"""v0 프롬프트에서 출발해 단계별 반복(staged.loop)을 돈다.
실행: python scripts/run_loop.py <prefix> <rounds> [--start 프롬프트 파일] [--n-cases N] [--mini-max N]
  --n-cases   한 바퀴에 분석할 실패 사례 수 (기본 12)
  --mini-max  고정 평가할 후보 수 상한. 빨리 끝까지 돌려 볼 때만 쓴다 (기본 전부)
기록은 <TAGEVO_OUT_DIR>/tag_llm/staged/<prefix>_r<바퀴>/ 와 <prefix>_loop.json 에 남는다. 같은 prefix 로 다시 돌리면 끝난 호출은 재사용한다."""
import argparse, json
from tagevo.env import load_env; load_env()
from tagevo import staged as SG, tag_llm as TL
ap = argparse.ArgumentParser()
ap.add_argument("prefix"); ap.add_argument("rounds", type=int)
ap.add_argument("--start"); ap.add_argument("--n-cases", type=int); ap.add_argument("--mini-max", type=int)
a = ap.parse_args()
start = open(a.start).read() if a.start else TL.PROMPT_V0
d = TL.root() / TL.prompt_id(start); d.mkdir(exist_ok=True); (d / "prompt.txt").write_text(start)
extra = {k: v for k, v in (("n_cases", a.n_cases), ("mini_max", a.mini_max)) if v is not None}
hist = SG.loop(start, start, rounds=a.rounds, prefix=a.prefix, **extra)       # 첫 바퀴는 이전 버전이 없다 (ref = 출발점)
print(json.dumps([{k: h[k] for k in ("round", "start_pid", "prompt_id", "unchanged", "note", "minutes", "n_hypotheses")} for h in hist], ensure_ascii=False, indent=1))
