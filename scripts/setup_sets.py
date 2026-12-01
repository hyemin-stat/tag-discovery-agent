"""분할·평가 집합을 만든다 (LLM 호출 없음). 먼저 `python -m tagevo.feature_baseline_v1` 로 기준선 features 를 만들어 둔다.
다른 데이터는 환경 변수(예: `source scripts/amz_movies.env.sh`)를 먼저 건다. 집합 이름·규칙은 데이터와 무관하게 같다."""
import json
from tagevo.env import load_env; load_env()
from tagevo import content_rec_eval_v3 as ev, dev as D, auc_eval as AE, fixed_eval as FE, devsets as L, tag_llm as TL
print("source", ev.Config().source_dir, "| out", ev.Config().out_dir, "| Y1", ev.Y1, "| Y2", ev.Y2)
S, _ = ev._split("holdout_y1")
print("holdout_y1 고객", S.customer_id.nunique(), "이력", int((S.role == "hist").sum()), "정답", int((S.role == "truth").sum()))
d1 = D.make_dev(1000, 10000, 7); dc = D.make_dev(**L.C_SPEC); da = D.make_dev(**L.A_SPEC)
assert da["dir"].endswith(L.DEV_A) and dc["dir"].endswith(L.DEV_C)
print("dev1000 코드", len(d1["codes"]), "| c500 코드", len(dc["codes"]), "| 분석용 A 고객", len(da["customers"]), "코드", len(da["codes"]), "(고객 소유", da["n_own_codes"], ")")
f = AE.make_set("final2000"); print("final2000 고객", len(f["customers"]), "tag 필요 코드", f["n_codes"])
x = FE.make_set("fix2000"); t = FE._task("fix2000")
print("fix2000 코드", len(x["codes"]), "고객", len(x["customers"]), "정답", sum(len(v[1]) for v in t["rows"].values()), "article", len(t["articles"]))
print("상품 입력", len(TL.product_inputs()), "v0 prompt_id", TL.prompt_id(TL.PROMPT_V0))
