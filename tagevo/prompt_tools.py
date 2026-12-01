"""프롬프트 검사와 실패 사례를 글로 줄이는 함수.

    check_prompt     형식이 깨졌거나 특정 상품 정보가 들어간 후보 프롬프트를 막는다
    _failure_text    failure_cases.get_failure_cases 의 결과를 LLM 이 읽을 글로 바꾼다
    _tags_of         product_code → 그 프롬프트 버전의 tag 목록
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import pandas as pd

from . import tag_llm as TL

MAX_PREVIEW = 20


# ---------------------------------------------------------------- features (best / 후보)
@lru_cache(maxsize=1)
def _baseline_features() -> pd.DataFrame:
    return pd.read_parquet(TL.Config().out_dir / "feature_baseline" / "v1" / "features.parquet", columns=["article_id", "features"])


def _features(pid: str, prompt: str | None) -> pd.DataFrame:
    """'baseline' 이면 noun chunk 기준선, 아니면 그 프롬프트의 캐시 tag 로 만든 features (메타 5칸 + tags)."""
    return _baseline_features() if pid == "baseline" else TL.build_features(prompt)


def _tags_of(pid: str, codes) -> dict:
    """product_code → tag 목록 (baseline 이면 noun chunk)."""
    if pid == "baseline":
        P = TL.product_inputs().set_index("product_code")
        return {c: list(P.at[c, "noun_chunks"]) for c in codes if c in P.index}
    f = TL.root() / pid / "tags.jsonl"
    out = {}
    if f.exists():
        for l in f.open():
            it = json.loads(l)
            if it["product_code"] in codes:
                out[it["product_code"]] = it["tags"]
    return out


# ---------------------------------------------------------------- 프롬프트 검사
CODE_RE = re.compile(r"\b0\d{6}(\d{3})?\b")
# 2026-11-15 결정: 상위 의미(스타일·용도·분위기 등) tag 를 금지·축소하는 규칙은 받지 않는다 (탐색 방향 강제)
# 2026-11-15 결정(좁힘): 상위 의미 tag '전체'를 금지하는 문장만 막는다. 언제 붙일지 범위를 정하는 조건문
#   ("do not add this tag when the combination is generic")이나 tag 가 아닌 것을 말하는 문장("without diluting the specific style")은 통과
_HIGHER = r"(style|occasion|mood|vibe|aesthetic|lifestyle|use[- ]case|usage|activity|context|contextual|semantic|higher[- ]level|abstract)"
_TAGN = r"(tags?|phrases?|terms?|labels?|descriptors?|keywords?)"
_BAN = r"\b(do not|don't|never|avoid|no|omit|exclude|remove|drop)\b"
BAN_HIGHER_RE = re.compile(
    _BAN + r"[^.\n;:]{0,40}\b" + _HIGHER + r"s?\b(?:[-, /]|\bor\b|\band\b|" + _HIGHER + r"s?|related|level|based|type|oriented){0,40}?\s*\b" + _TAGN + r"\b"   # "avoid style or mood tags"
    r"|" + _BAN + r"[^.\n;:]{0,30}\b" + _TAGN + r"\b\s+(about|for|describing|that describe|that name|naming|of|on)\b[^.\n]{0,30}\b" + _HIGHER + r"s?\b", re.I)  # "never add tags about style"
_SCOPED_RE = re.compile(r"\b(when|if|unless|where|whose|only for|except)\b|^[\W\d]*(\*\*[^*]*\*\*\W*)?for\b", re.I)   # "For swimwear products, do not …" 도 범위 지정


def ban_higher(prompt: str) -> str | None:
    """상위 의미 tag 전체를 금지하는 문장이 있으면 그 문장, 없으면 None. 조건이 붙은 문장(when/if/unless …)은 범위 지정으로 보고 통과시킨다."""
    for s in re.split(r"(?<=[.!?])\s+|\n", re.sub(r"\b(e\.g|i\.e|etc|vs)\.", r"\1", prompt)):   # 약어의 마침표에서 문장이 끊기지 않게
        if BAN_HIGHER_RE.search(s) and not _SCOPED_RE.search(s):
            return s.strip()
    return None


def check_prompt(prompt: str, seen_names: set[str]) -> list[str]:
    """형식이 깨졌거나 특정 상품 정보가 들어간 프롬프트를 막는다. 문제 목록(비면 통과)."""
    bad = []
    if "{products}" not in prompt:
        bad.append("'{products}' 자리가 없음 (상품 입력이 들어갈 자리)")
    if '"items"' not in prompt or "product_code" not in prompt or '"tags"' not in prompt:
        bad.append('출력 JSON 형식 지시({"items": [{"product_code", ..., "tags"}]})가 없음')
    if CODE_RE.search(prompt.replace("{products}", "")):
        bad.append("product_code·article_id 로 보이는 숫자가 있음")
    if (m := ban_higher(prompt)):
        bad.append(f"상위 의미(스타일·용도·분위기 등) tag 전체를 금지하는 규칙이 있음: '{m[:120]}' — 이 방향은 받지 않습니다. "
                   "구체 디테일을 지키고 싶으면 상위 의미 tag 를 막지 말고 구체 디테일 tag 를 함께 쓰게 하세요")
    low = prompt.lower()
    hit = sorted(n for n in seen_names if len(n) >= 6 and n in low)
    if hit:
        bad.append(f"실패 사례에서 본 상품명이 들어 있음: {hit[:5]}")
    return bad


# ---------------------------------------------------------------- 실패 사례 글로 줄이기
def _feat(f, k=10):
    return "[" + ", ".join(f[:k]) + (", …" if len(f) > k else "") + "]"


def _tags(f):
    return "[" + ", ".join(f) + "]"


def _score_line(name: str, c: dict) -> str:
    """점수 = 메타 몫 + tag 몫, tag 기여 상위 2.
    2026-11-15 결정: 기여가 가장 낮은 tag(하위)는 보여 주지 않는다. 한 고객 기준의 음수 기여를 보고 tag 를 줄이는 가설이 나왔다."""
    if not c.get("top") and not c.get("meta_items"):
        return f"{name}: 기여 없음"
    hi = ", ".join(f"'{x['feature']}' {x['contrib']:+.3f}" for x in c["top"][:2] if x["contrib"] > 0)
    return f"{name} {c['score']:.3f} = 메타 {c['meta']:+.3f} + tag {c['tags']:+.3f}" + (f" (상위 {hi})" if hi else "")


def _desc_item(x: dict, indent="    ") -> str:
    return (f"{indent}[{x['type']}] '{x['name']}' code {x['product_code']}" + (f" ({x['cos']:.2f})" if x.get("cos") is not None else "")
            + (f"  구매 {x['bought']}" if x.get("bought") else "")
            + f"\n{indent}  설명: {x.get('description', '')}\n{indent}  tags: {_tags(x['tags'])}")


def _failure_text(r: dict) -> str:
    o = r["overall"]
    head = (f"[{r['sort']} / {r['level']}{' / ' + r['kind'] if r['kind'] else ''}] 정답 {o['rows']}개, hit@100 {o['hit100']}, "
            f"순위%중앙값 {o['rank_pct_median']}" + (f" (ref {o['rank_pct_median_ref']}, 좋아짐 {o['share_improved']:.0%} / 나빠짐 {o['share_worsened']:.0%})"
                                                  if "rank_pct_median_ref" in o else "") + f", 대상 묶음 {o['groups_eligible']}")
    out = [head, "tags 는 메타(상품 종류·색 등, 프롬프트로 못 바꿈)를 뺀 것. (0.xx) = 상품 벡터 코사인. 순위는 숫자가 작을수록 좋다 (1위가 가장 좋음, 순위% 0 이 1위). "
                 "code = product_code (_tpe_preview_tags 에 이 값을 넣는다). 구매 YYYY-MM = 이 고객이 그 상품을 산 달. "
                 "CO-PURCHASED = 다른 고객들이 정답과 함께 많이 산 상품 (평가에 쓰지 않는 고객의 구매 기록, 괄호 = 지금 tags 로 본 정답과의 가까움)."]
    for g in r["groups"]:
        out.append(f"\n## 묶음 [{g['group']}] 정답 {g['n_truth']}회·고객 {g['n_customers']}명, 순위% {g['rank_pct_median']}"
                   + (f" (ref {g['rank_pct_median_ref']}, {'ref 보다 나빠짐' if g['delta_pct_median'] > 0 else 'ref 보다 좋아짐' if g['delta_pct_median'] < 0 else 'ref 와 같음'} {g['delta_pct_median']:+.2f})" if "rank_pct_median_ref" in g else "")
                   + f", hit@100 {g['hit100']}")
        if g["co_purchased"]:
            out.append("이 묶음 정답 고객들이 많이 산 상품: " + " | ".join(f"[{c['type']}] '{c['name']}' {c['share']:.0%} {_tags(c['tags'][:4])}" for c in g["co_purchased"]))
        co_shown = {}                                                # 같은 정답 상품의 CO-PURCHASED 는 묶음 안에서 한 번만
        for k, c in enumerate(g["cases"], 1):
            t, hs = c["truth"], c["history_summary"]
            rr = f"{c['truth_rank']}위 / {c['n_cand']}개 중 (1위가 가장 좋음)"
            if "truth_rank_ref" in c:                                # 2026-11-15: '(ref 5749)' 만 보이면 모델이 큰 숫자를 더 좋은 순위로 읽었다 → 어느 쪽이 나은지 글로 적는다
                now, ref_ = int(c["truth_rank"]), int(c["truth_rank_ref"])
                rr += f". ref 버전에서는 {ref_}위 → 지금 버전이 ref 보다 " + (f"{ref_ - now}계단 좋음" if now < ref_ else f"{now - ref_}계단 나쁨" if now > ref_ else "같음")
            out.append(f"\n### 사례 {k}")
            out.append(f"TARGET [{t['type']}] '{t['name']}' code {t['product_code']}" + (f"  구매 {t['bought']}" if t.get("bought") else "") + f"  순위 {rr}\n  설명: {t.get('description', '')}\n  tags: {_tags(t['tags'])}"
                       + (f"\n  tags(ref): {_tags(t['tags_ref'])}" if "tags_ref" in t else ""))
            if c.get("co_purchased") and t["product_code"] in co_shown:
                mine = [x["name"] for x in c["co_purchased"] if x["in_history"]]
                out.append(f"CO-PURCHASED 사례 {co_shown[t['product_code']]}과 같음" + (f" (이 고객 이력에도 있음: {', '.join(mine)})" if mine else ""))
            elif c.get("co_purchased"):
                co_shown[t["product_code"]] = k
                out.append("CO-PURCHASED\n"
                           + "\n".join(_desc_item(x) + f"\n      정답 구매자 {x['n_target']:,}명 중 {x['n_both']:,}명이 함께 구매"
                                       + (" · 이 고객 이력에도 있음" if x["in_history"] else "") for x in c["co_purchased"]))
            if c["competitors"]:
                w = c["competitors"][0]
                out.append(f"COMPETITOR 1위(오답) [{w['type']}] '{w['name']}' code {w['product_code']}\n  설명: {w.get('description', '')}\n  tags: {_tags(w['tags'])}")
                if len(c["competitors"]) > 1:
                    out.append("  2·3위: " + " | ".join(f"[{x['type']}] '{x['name']}' code {x['product_code']}" for x in c["competitors"][1:]))
            out.append(f"HISTORY {hs['n_items']}개 (" + ", ".join(f"{x} {n}" for x, n in hs["types"]) + ")")
            for label, key in (("정답과 가까운 이력", "history_near_truth"), ("경쟁 1위와 가까운 이력", "history_near_comp1"),
                               ("그 밖의 이력(무작위)", "history_other")):
                if c[key]:
                    out.append(f"  {label}:\n" + "\n".join(_desc_item(x) for x in c[key]))
            # 2026-11-15 결정: SCORE 줄(메타 몫·tag 몫·tag 별 기여)은 보여 주지 않는다.
            # 한 고객 기준의 분해 숫자로 '메타 차이는 tag 로 못 메운다', '음수 기여 tag 는 빼자' 같은 결론을 냈다.
    return "\n".join(out)
