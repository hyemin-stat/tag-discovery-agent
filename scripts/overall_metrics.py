"""고정 평가(fix2000)의 모든 지표 (오답과 동점인 정답은 절반으로 센다).
인자: 이름=prompt_id ... (기본 정보만·기준선·v0 는 항상 포함). 구간: 전체 / 같은 종류(이력에 있는 상품 종류) / cross-sell(이력에 없는 종류). 차이는 v0·기준선 대비.
결과 표는 <TAGEVO_OUT_DIR>/tag_llm/reports/overall_metrics.parquet 에도 저장한다."""
import sys
import numpy as np, pandas as pd
from tagevo.env import load_env; load_env()
from tagevo import fixed_eval as FE, tag_llm as TL
from tagevo.feature_embed import item_matrix
from tagevo.auc_eval import _baseline_features
R = TL.root(); PR = {"기본 정보만": "META", "기준선": None, "v0": TL.PROMPT_V0}
for a in sys.argv[1:]:
    k, pid = a.split("="); PR[k] = (R / pid / "prompt.txt").read_text()
task = FE._task(); arts = task["articles"]; KS = (10, 50, 100)
A = TL.articles(); typ = A.assign(article_id=A.article_id.astype(str)).set_index("article_id").product_type_name.reindex(arts).to_numpy()
def metrics(pos, auc):
    n = len(pos); i = np.arange(1, n + 1); m = {"AUC": auc.mean(), "MRR": 1 / pos[0], "MAP": (i / pos).mean()}
    for k in KS:
        hit = pos <= k
        m[f"Hit@{k}"] = float(hit.any()); m[f"Recall@{k}"] = hit.mean()
        m[f"NDCG@{k}"] = (1 / np.log2(1 + pos[hit])).sum() / (1 / np.log2(2 + np.arange(min(n, k)))).sum()
    return m
rows, TIE = [], {}
for name, p in PR.items():
    ties = []
    if p == "META":
        F = pd.DataFrame({"article_id": A.article_id.astype(str), "features": [list(dict.fromkeys(x for x in (TL._val(getattr(r, c)) for c in TL.META_FIELDS) if x)) for r in A.itertuples(index=False)]})
    else:
        assert p is None or FE.missing_codes(TL.prompt_id(p)) == 0, name
        F = _baseline_features() if p is None else TL.build_features(p)
        F = F[["article_id", "features"]].copy(); F["article_id"] = F.article_id.astype(str)
    X = item_matrix(F.set_index("article_id").features.reindex(arts).map(lambda f: list(f) if isinstance(f, (list, np.ndarray)) else []))
    for c, (h, t, neg) in task["rows"].items():
        s = X @ X[h].mean(0); sn = np.sort(s[neg]); st = s[t]
        lo_, hi_ = np.searchsorted(sn, st, "left"), np.searchsorted(sn, st, "right")
        auc = (lo_ + hi_) / 2 / len(sn); above = len(sn) - hi_ + (hi_ - lo_) / 2; ties.append(((hi_ - lo_) > 0).mean())
        ht = set(typ[h]); xt = np.array([typ[i] not in ht for i in t])
        for seg, mk in (("전체", np.ones(len(t), bool)), ("같은 종류", ~xt), ("cross-sell", xt)):
            if mk.any():
                a = np.sort(above[mk]); rows.append(dict(p=name, c=c, seg=seg, n=int(mk.sum()), **metrics(a + np.arange(1, len(a) + 1), auc[mk])))
    TIE[name] = float(np.mean(ties))
(R / "reports").mkdir(exist_ok=True)
D = pd.DataFrame(rows); D.to_parquet(str(R / "reports" / "overall_metrics.parquet")); print("오답과 동점인 정답 비율", {k: round(v, 3) for k, v in TIE.items()})
M = ["AUC", "MRR", "MAP"] + [f"{m}@{k}" for m in ("Hit", "Recall", "NDCG") for k in KS]
rng = np.random.default_rng(0)
for seg, G in D.groupby("seg", sort=False):
    x = G[G.p == "v0"]; print(f"\n## {seg} | 고객 {len(x)} 정답 {int(x.n.sum())}\n|프롬프트|" + "|".join(M) + "|")
    for p, r in G.groupby("p")[M].mean().reindex(list(PR)).iterrows(): print(f"|{p}|" + "|".join(f"{v:.4f}" for v in r) + "|")
    W = G.pivot(index="c", columns="p", values=M); idx = rng.integers(0, len(W), (2000, len(W)))
    for ref in ("v0", "기준선"):
        print(f"# {ref} 대비 차이 (* = 95% 구간이 0을 벗어남)")
        for p in PR:
            if p in (ref, "기본 정보만"): continue
            out = []
            for m in M:
                d = (W[m][p] - W[m][ref]).to_numpy(); b = d[idx].mean(1); lo, hi = np.quantile(b, [.025, .975]); out.append(f"{d.mean():+.4f}{'*' if lo > 0 or hi < 0 else ''}")
            print(f"|{p}|" + "|".join(out) + "|")
