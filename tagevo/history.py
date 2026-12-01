"""지난 시도 요약: 프롬프트 변경 전후 차이(_rule_diff)와 dev 기록(log.jsonl)의 점수순 요약(log_digest)."""
from __future__ import annotations

import json

from . import tag_llm as TL
from .dev import dev_dir

LOG_SHOW = 5
EX_TYPES = ("Trousers", "Dress", "Sweater")      # tag 변화 예시로 보여 줄 상품 종류 (모든 시도에 같은 상품을 쓰려고 고정)


def _prompt_text(pid: str) -> str | None:
    f = TL.root() / pid / "prompt.txt"
    return f.read_text() if pid and pid != "baseline" and f.exists() else None


def _tag_cache(pid: str) -> dict:
    f = TL.root() / pid / "tags.jsonl"
    return {json.loads(l)["product_code"]: json.loads(l)["tags"] for l in f.open()} if pid and f.exists() else {}


def _rule_diff(old: str | None, new: str | None) -> str:
    """프롬프트 변경 전후: 실제로 빠진 줄(-)과 들어간 줄(+)."""
    import difflib
    if not old or not new:
        return "  (프롬프트 원문 없음)"
    L = [l for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
         if l[:1] in "+-" and not l.startswith(("+++", "---")) and l[1:].strip()]
    return "\n".join(f"  {l[0]} {l[1:].strip()}" for l in L) or "  (차이 없음)"


def log_digest(dev_C: str, k: int = LOG_SHOW) -> str:
    """지난 시도(미니 평가한 후보)를 점수순으로. 시도마다 바뀐 지침, 같은 상품의 tag 전후, 평가 결과와 불확실성."""
    f = dev_dir(dev_C) / "log.jsonl"
    if not f.exists():
        return "(지난 시도 없음 — 이번이 첫 반복)"
    L = [json.loads(l) for l in f.open()][-k:]
    tries = [(r, m) for r in L for m in r.get("minis", [])]
    if not tries:
        return "(미니 평가까지 간 시도 없음)"
    caches = {pid: _tag_cache(pid) for pid in {m["prompt_id"] for _, m in tries} | {r.get("best_before") for r, _ in tries}}
    common = set.intersection(*(set(c) for c in caches.values() if c)) if any(caches.values()) else set()
    P = TL.product_inputs(); P = P[P.product_code.isin(common)].sort_values("product_code")
    ex = [P[P.product_type_name == t].iloc[0] for t in EX_TYPES if (P.product_type_name == t).any()]
    from . import fixed_eval as FE
    v0 = TL.prompt_id(TL.PROMPT_V0); v0s = FE.cached(v0)

    def score(r, m):                                                 # 같은 조건(고정 상품 평가, v0 대비)으로 다시 잰 점수가 있으면 그것을 쓴다
        a = FE.cached(m["prompt_id"])
        return (FE.paired(a, v0s), True) if a is not None and v0s is not None else (m["result"], False)
    scored = [(r, m, *score(r, m)) for r, m in tries]
    out = [f"점수 = 고정 상품 평가의 AUC 차이. 모든 시도를 같은 고객·같은 상품에서 같은 기준(처음 프롬프트 {v0}) 대비로 쟀으므로 시도끼리 비교할 수 있다. "
           "구간이 0 을 걸치면 효과가 있다고 말할 수 없다.",
           "tag 변화 예시의 상품: " + " / ".join(f"[{r.product_type_name}] {r.description[:90]}" for r in ex)]
    for r, m, res, same in sorted(scored, key=lambda x: (not x[3], -x[2]["diff"])):
        base = r.get("best_before")
        out.append(f"\n### 시도 {m['prompt_id']} (반복 {r.get('iteration')}의 {m['id']}, {base} 를 고친 것)  점수 {res['diff']:+.4f} [{res['lo']:+.4f}, {res['hi']:+.4f}], "
                   f"좋아진 고객 {res['improved']:.0%} / 나빠진 고객 {res['worsened']:.0%}"
                   + ("" if same else f" — 다른 조건(옛 미니 평가 200명, {base} 대비)의 점수라 위 시도들과 비교할 수 없다"))
        out.append("바뀐 지침 (- 빠짐, + 들어감):\n" + _rule_diff(_prompt_text(base), _prompt_text(m["prompt_id"])))
        if ex:
            out.append("tag 변화 예시:\n" + "\n".join(
                f"  [{e.product_type_name}] 전 {caches.get(base, {}).get(e.product_code, [])}\n  {' ' * (len(e.product_type_name) + 2)} 후 {caches[m['prompt_id']].get(e.product_code, [])}" for e in ex))
        if r.get("prompt_id") == m["prompt_id"] and r.get("confirm"):
            old = r["confirm"].startswith("recall@100")
            out.append("확인 평가(500명): " + r["confirm"] + (" — 지금은 쓰지 않는 옛 지표(recall@100)로 잰 결과다" if old else ""))
    return "\n".join(out)
