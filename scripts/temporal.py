"""시간 분할 test (이력 = 1년차, 정답 = 2년차 새 코드)에서 cold-start: 2년차에 처음 팔린 상품이 정답일 때의 순위.
상품 집합 = 고정 2,000 코드(1년차 인기, tag 있음) + 2년차에 처음 팔린 코드 중 구매자 수 상위 N_COLD (tag 새로 생성).
고객 = temporal 분할 고객 중 이력이 고정 코드 안에 있고 정답이 상품 집합 안에 있는 사람. 오답 = 상품 집합의 article 중 그 고객이 산 코드가 아닌 것 전부.
인자: <N_COLD> 이름=prompt_id ... (기준선·v0 는 항상 포함). 신상품 tag 는 여기서 새로 생성한다.
주의: 이 분할은 test 다. 프롬프트를 고르는 데 쓰지 않는다."""
import json, sys
import numpy as np, pandas as pd
from tagevo.env import load_env; load_env()
from tagevo import fixed_eval as FE, tag_llm as TL, content_rec_eval_v3 as ev
from tagevo.feature_embed import item_matrix
from tagevo.auc_eval import _baseline_features
N_COLD = int(sys.argv[1]); R = TL.root()
PR = {"기준선": None, "v0": TL.PROMPT_V0}
for a in sys.argv[2:]:
    k, pid = a.split("="); PR[k] = (R / pid / "prompt.txt").read_text()
T = ev._tx(); first = T.groupby("code").t_dat.min()
# 데이터에 따라 temporal 분할 대상 고객이 N_EVAL(10,000)보다 적을 수 있다 → 있는 만큼 전부 쓴다
_h1 = ev._between(T, ev.Y1); _nc = _h1.groupby("customer_id").code.nunique(); _ok = set(_nc[_nc >= ev.MIN_CODES].index)
_h2 = ev._between(T, ev.Y2); _h2 = _h2[_h2.customer_id.isin(_ok)]; _own = set(zip(_h1.customer_id, _h1.code))
_pool = _h2[[(c, cd) not in _own for c, cd in zip(_h2.customer_id, _h2.code)]].customer_id.nunique()
_rep = _h2[[(c, cd) in _own for c, cd in zip(_h2.customer_id, _h2.code)]]
print(f"temporal 대상 고객 {_pool:,} | 재구매(1년차에 산 코드를 2년차에 다시 산 경우) {len(_rep):,}건, 고객 {_rep.customer_id.nunique():,}명", flush=True)
ev.N_EVAL = min(ev.N_EVAL, _pool)
S, _ = ev._split("temporal")
warm = set(FE.make_set()["codes"]); ok = set(TL.product_inputs().product_code)
y2 = ev._between(T, ev.Y2); y2 = y2[~y2.customer_id.isin(set(S.customer_id))]                 # 인기 순위는 평가 고객을 빼고 센다
cold_all = set(first[first >= ev.Y2[0]].index) & ok
cold = list(y2[y2.code.isin(cold_all)].groupby("code").customer_id.nunique().sort_values(ascending=False).index[:N_COLD])
print(f"2년차에 처음 팔린 코드 {len(cold_all):,} 중 상위 {len(cold):,} 사용 | 기존 코드 {len(warm):,}", flush=True)
codes = sorted(warm | set(cold)); coldset = set(cold)
A = TL.articles(); A["article_id"] = A.article_id.astype(str); A = A[A.product_code.isin(codes)].sort_values("article_id").reset_index(drop=True)
arts = A.article_id.tolist(); ix = pd.Series(np.arange(len(A)), index=arts); acode = A.product_code.to_numpy(); typ = A.product_type_name.to_numpy()
is_cold = np.isin(acode, list(coldset))
own = S.groupby("customer_id").code.agg(lambda c: list(set(c)))
Su = S[S.article_id.astype(str).isin(ix.index)]
rows_c = {}
for c, g in Su.groupby("customer_id"):
    a = g.article_id.astype(str); h = ix[a[g.role == "hist"]].to_numpy(); t = ix[a[g.role == "truth"]].to_numpy()
    h = h[~is_cold[h]]
    if len(h) and len(t): rows_c[c] = (h, t, ~np.isin(acode, own[c]))
print(f"고객 {len(rows_c):,} | 정답 {sum(len(t) for _, t, _ in rows_c.values()):,} (신상품 {sum(int(is_cold[t].sum()) for _, t, _ in rows_c.values()):,}) | 후보 article {len(arts):,} (신상품 {int(is_cold.sum()):,})", flush=True)
KS = (10, 50, 100)
def metrics(pos, auc):
    n = len(pos); i = np.arange(1, n + 1); m = {"AUC": auc.mean(), "MRR": 1 / pos[0], "MAP": (i / pos).mean()}
    for k in KS:
        hit = pos <= k
        m[f"Hit@{k}"] = float(hit.any()); m[f"Recall@{k}"] = hit.mean()
        m[f"NDCG@{k}"] = (1 / np.log2(1 + pos[hit])).sum() / (1 / np.log2(2 + np.arange(min(n, k)))).sum()
    return m
out = []
for name, p in PR.items():
    if p is None: F = _baseline_features()
    else:
        g = TL.run(p, codes, workers=TL.WORKERS); print(name, g, flush=True); F = TL.build_features(p)
    F = F[["article_id", "features"]].copy(); F["article_id"] = F.article_id.astype(str)
    feats = F.set_index("article_id").features.reindex(arts).map(lambda f: list(f) if isinstance(f, (list, np.ndarray)) else [])
    print(name, "feature 없는 article", int((feats.map(len) == 0).sum()), "| 신상품 평균 feature 수", round(feats[is_cold].map(len).mean(), 2), "기존", round(feats[~is_cold].map(len).mean(), 2), flush=True)
    X = item_matrix(feats)
    for c, (h, t, neg) in rows_c.items():
        s = X @ X[h].mean(0); st = s[t]; ht = set(typ[h])
        xt = np.array([typ[i] not in ht for i in t]); cd = is_cold[t]
        for pool, pm in (("전체 후보", neg), ("신상품 후보만", neg & is_cold)):
            sn = np.sort(s[pm]); auc = (np.searchsorted(sn, st, "left") + np.searchsorted(sn, st, "right")) / 2 / len(sn); above = len(sn) - np.searchsorted(sn, st, "right")
            segs = (("전체 정답", np.ones(len(t), bool)), ("기존 상품 정답", ~cd), ("신상품 정답 (cold-start)", cd), ("신상품 + cross-sell", cd & xt), ("cross-sell 정답 (이력에 없는 종류)", xt)) if pool == "전체 후보" else (("신상품 정답 (cold-start)", cd),)
            for seg, mk in segs:
                if mk.any():
                    a = np.sort(above[mk]); out.append(dict(p=name, c=c, pool=pool, seg=seg, n=int(mk.sum()), **metrics(a + np.arange(1, len(a) + 1), auc[mk])))
(R / "reports").mkdir(exist_ok=True)
D = pd.DataFrame(out); D.to_parquet(str(R / "reports" / "temporal.parquet"))
cols = ["AUC", "MRR", "MAP"] + [f"{m}@{k}" for m in ("Hit", "Recall", "NDCG") for k in KS]
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.4f}".format)
for (pool, seg), g in D.groupby(["pool", "seg"], sort=False):
    x = g[g.p == "v0"]; print(f"\n## [{pool}] {seg} | 고객 {len(x)} 정답 {int(x.n.sum())}")
    print(g.groupby("p")[cols].mean().reindex(list(PR)).T.to_string())
rng = np.random.default_rng(0)
print("\n# 차이 (* = 95% 구간이 0을 벗어남)")
for (pool, seg), g in D.groupby(["pool", "seg"], sort=False):
    W = g.pivot(index="c", columns="p", values=cols).dropna(); idx = rng.integers(0, len(W), (2000, len(W)))
    print(f"## [{pool}] {seg}\n|비교|" + "|".join(cols) + "|")
    for p in PR:
        for ref in ("v0", "기준선"):
            if p in ("기준선", ref): continue
            o = []
            for m in cols:
                d = (W[m][p] - W[m][ref]).to_numpy(); b = d[idx].mean(1); lo, hi = np.quantile(b, [.025, .975]); o.append(f"{d.mean():+.4f}{'*' if lo > 0 or hi < 0 else ''}")
            print(f"|{p} − {ref}|" + "|".join(o) + "|")
