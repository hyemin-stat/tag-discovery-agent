"""v0 프롬프트에서 출발해 단계별 반복(staged.loop)을 돈다. 인자: <prefix> <rounds> [시작 프롬프트 파일]
기록은 <TAGEVO_OUT_DIR>/tag_llm/staged/<prefix>_r<바퀴>/ 와 <prefix>_loop.json 에 남는다. 같은 prefix 로 다시 돌리면 끝난 호출은 재사용한다."""
import json, sys
from tagevo.env import load_env; load_env()
from tagevo import staged as SG, tag_llm as TL
start = open(sys.argv[3]).read() if len(sys.argv) > 3 else TL.PROMPT_V0
d = TL.root() / TL.prompt_id(start); d.mkdir(exist_ok=True); (d / "prompt.txt").write_text(start)
hist = SG.loop(start, start, rounds=int(sys.argv[2]), prefix=sys.argv[1])       # 첫 바퀴는 이전 버전이 없다 (ref = 출발점)
print(json.dumps([{k: h[k] for k in ("round", "start_pid", "prompt_id", "unchanged", "note", "minutes", "n_hypotheses")} for h in hist], ensure_ascii=False, indent=1))
