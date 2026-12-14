"""후보 프롬프트를 검사하고, 실패 사례를 LLM 이 읽을 글로 바꾼다.

check_prompt   형식이 깨졌거나 특정 상품 정보가 들어간 프롬프트를 막는다
rule_diff      프롬프트에서 바뀐 줄만 보인다
case_text      failure_cases 의 사례 하나를 글로 바꾼다
"""
from __future__ import annotations

import difflib
import re

# ---- 프롬프트 검사 ----

# 상품 코드 = Amazon ASIN (B0 로 시작하는 10자리, 또는 ISBN-10 모양)
CODE_RE = re.compile(r"\b(B0[0-9A-Z]{8}|\d{9}[0-9X])\b")

# 스타일·용도·분위기 같은 상위 의미 tag 를 통째로 금지하는 문장. 탐색 방향을 막으므로 받지 않는다
_HIGHER = r"(style|occasion|mood|vibe|aesthetic|lifestyle|use[- ]case|usage|activity|context|contextual|semantic|higher[- ]level|abstract)"
_TAGN = r"(tags?|phrases?|terms?|labels?|descriptors?|keywords?)"
_BAN = r"\b(do not|don't|never|avoid|no|omit|exclude|remove|drop)\b"
BAN_HIGHER_RE = re.compile(
    # 예: "avoid style or mood tags"
    _BAN + r"[^.\n;:]{0,40}\b" + _HIGHER + r"s?\b(?:[-, /]|\bor\b|\band\b|" + _HIGHER + r"s?|related|level|based|type|oriented){0,40}?\s*\b" + _TAGN + r"\b"
    # 예: "never add tags about style"
    r"|" + _BAN + r"[^.\n;:]{0,30}\b" + _TAGN + r"\b\s+(about|for|describing|that describe|that name|naming|of|on)\b[^.\n]{0,30}\b" + _HIGHER + r"s?\b",
    re.I,
)
# 조건이 붙어 일부 상품에만 적용되는 문장은 받는다. 예: "when the film is generic", "For anime, do not …"
SCOPED_RE = re.compile(r"\b(when|if|unless|where|whose|only for|except)\b|^[\W\d]*(\*\*[^*]*\*\*\W*)?for\b", re.I)


def find_ban(prompt: str) -> str | None:
    """상위 의미 tag 를 통째로 금지하는 첫 문장. 없으면 None."""
    text = re.sub(r"\b(e\.g|i\.e|etc|vs)\.", r"\1", prompt)          # 약어의 마침표에서 문장이 끊기지 않게
    for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
        if BAN_HIGHER_RE.search(sentence) and not SCOPED_RE.search(sentence):
            return sentence.strip()
    return None


def check_prompt(prompt: str, seen_names: set[str]) -> list[str]:
    """프롬프트의 문제를 모두 찾는다.

    Args:
        prompt: 후보 프롬프트.
        seen_names: 실패 사례에 나온 상품 이름 (소문자).

    Returns:
        문제 목록. 비어 있으면 통과. 이 글은 프롬프트를 다시 쓰는 LLM 에게 그대로 전달된다.
    """
    problems = []
    if "{products}" not in prompt:
        problems.append("'{products}' 자리가 없음 (상품 입력이 들어갈 자리)")
    if '"items"' not in prompt or "product_code" not in prompt or '"tags"' not in prompt:
        problems.append('출력 JSON 형식 지시({"items": [{"product_code", ..., "tags"}]})가 없음')
    if CODE_RE.search(prompt.replace("{products}", "")):
        problems.append("상품 코드(ASIN)로 보이는 문자열이 있음")
    ban = find_ban(prompt)
    if ban:
        problems.append(f"상위 의미(스타일·용도·분위기 등) tag 전체를 금지하는 규칙이 있음: '{ban[:120]}' — 이 방향은 받지 않습니다. "
                        "구체 디테일을 지키고 싶으면 상위 의미 tag 를 막지 말고 구체 디테일 tag 를 함께 쓰게 하세요")
    names = sorted(name for name in seen_names if len(name) >= 6 and name in prompt.lower())
    if names:
        problems.append(f"실패 사례에서 본 상품명이 들어 있음: {names[:5]}")
    return problems


def rule_diff(old: str, new: str) -> str:
    """프롬프트에서 빠진 줄(-)과 들어간 줄(+)만 보인다."""
    lines = [line for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
             if line[:1] in "+-" and not line.startswith(("+++", "---")) and line[1:].strip()]
    return "\n".join(f"  {line[0]} {line[1:].strip()}" for line in lines) or "  (차이 없음)"


# ---- 실패 사례를 글로 ----

LEGEND = (
    "tags 는 메타(장르·매체·배급사·관람 등급, 프롬프트로 못 바꿈)를 뺀 것. (0.xx) = 상품 벡터 코사인. 순위는 숫자가 작을수록 좋다 (1위가 가장 좋음, 순위% 0 이 1위). "
    "code = product_code (미리 보기 상품 preview_product_codes 에 이 값을 넣는다). 구매 YYYY-MM = 이 고객이 그 상품을 산 달. "
    "CO-PURCHASED = 다른 고객들이 정답과 함께 많이 산 상품 (평가에 쓰지 않는 고객의 구매 기록, 괄호 = 지금 tags 로 본 정답과의 가까움)."
)


def _tag_list(tags: list[str]) -> str:
    return "[" + ", ".join(tags) + "]"


def _bought(item: dict) -> str:
    return f"  구매 {item['bought']}" if item.get("bought") else ""


def _product_text(item: dict) -> str:
    """이력 상품이나 함께 팔린 상품 하나."""
    closeness = "" if item.get("cos") is None else f" ({item['cos']:.2f})"
    return (f"    [{item['type']}] '{item['name']}' code {item['product_code']}{closeness}{_bought(item)}\n"
            f"      설명: {item['description']}\n"
            f"      tags: {_tag_list(item['tags'])}")


def _overall_text(result: dict) -> str:
    """전체 요약 한 줄."""
    overall = result["overall"]
    compared = ""
    if "rank_pct_median_ref" in overall:
        compared = (f" (ref {overall['rank_pct_median_ref']}, 좋아짐 {overall['share_improved']:.0%}"
                    f" / 나빠짐 {overall['share_worsened']:.0%})")
    return (f"[{result['sort']} / genre] 정답 {overall['rows']}개, hit@100 {overall['hit100']}, "
            f"순위%중앙값 {overall['rank_pct_median']}{compared}, 대상 묶음 {overall['groups_eligible']}")


def _group_text(group: dict) -> str:
    """사례가 속한 장르 묶음의 요약 한 줄."""
    compared = ""
    if "rank_pct_median_ref" in group:
        delta = group["delta_pct_median"]
        reading = "ref 보다 나빠짐" if delta > 0 else "ref 보다 좋아짐" if delta < 0 else "ref 와 같음"
        compared = f" (ref {group['rank_pct_median_ref']}, {reading} {delta:+.2f})"
    return (f"## 묶음 [{group['group']}] 정답 {group['n_truth']}회·고객 {group['n_customers']}명, "
            f"순위% {group['rank_pct_median']}{compared}, hit@100 {group['hit100']}")


def _rank_text(case: dict) -> str:
    """정답의 순위. 숫자가 클수록 좋다고 잘못 읽는 일이 있어, 비교 프롬프트보다 나은지를 글로 적는다."""
    text = f"{case['truth_rank']}위 / {case['n_cand']}개 중 (1위가 가장 좋음)"
    if "truth_rank_ref" not in case:
        return text
    now, before = case["truth_rank"], case["truth_rank_ref"]
    reading = f"{before - now}계단 좋음" if now < before else f"{now - before}계단 나쁨" if now > before else "같음"
    return f"{text}. ref 버전에서는 {before}위 → 지금 버전이 ref 보다 {reading}"


def case_text(result: dict, group: dict, case: dict, case_id: str) -> str:
    """실패 사례 하나를 분석 LLM 이 읽을 글로 바꾼다.

    기여도(failure_cases.score_contribution)는 일부러 넣지 않는다. 고객 한 명의 숫자만 보고
    '메타 차이는 tag 로 못 메운다', '몫이 음수인 tag 는 빼자' 같은 결론을 냈기 때문이다.

    Args:
        result: failure_cases.get_failure_cases 의 결과.
        group: 사례가 속한 묶음.
        case: 사례.
        case_id: 글에 적을 사례 이름.
    """
    truth, summary = case["truth"], case["history_summary"]
    lines = [
        _overall_text(result),
        LEGEND,
        "",
        _group_text(group),
        "",
        f"### 사례 {case_id}",
        f"TARGET [{truth['type']}] '{truth['name']}' code {truth['product_code']}{_bought(truth)}  순위 {_rank_text(case)}",
        f"  설명: {truth['description']}",
        f"  tags: {_tag_list(truth['tags'])}",
    ]
    if "tags_ref" in truth:
        lines.append(f"  tags(ref): {_tag_list(truth['tags_ref'])}")

    if case["co_purchased"]:
        lines.append("CO-PURCHASED")
        for item in case["co_purchased"]:
            in_history = " · 이 고객 이력에도 있음" if item["in_history"] else ""
            lines += [_product_text(item), f"      정답 구매자 {item['n_target']:,}명 중 {item['n_both']:,}명이 함께 구매{in_history}"]

    if case["competitors"]:
        first, *others = case["competitors"]
        lines += [f"COMPETITOR 1위(오답) [{first['type']}] '{first['name']}' code {first['product_code']}",
                  f"  설명: {first['description']}",
                  f"  tags: {_tag_list(first['tags'])}"]
        if others:
            lines.append("  2·3위: " + " | ".join(f"[{x['type']}] '{x['name']}' code {x['product_code']}" for x in others))

    lines.append(f"HISTORY {summary['n_items']}개 (" + ", ".join(f"{genre} {n}" for genre, n in summary["types"]) + ")")
    for label, key in (("정답과 가까운 이력", "history_near_truth"), ("경쟁 1위와 가까운 이력", "history_near_comp1"),
                       ("그 밖의 이력(무작위)", "history_other")):
        if case[key]:
            lines += [f"  {label}:", *(_product_text(item) for item in case[key])]
    return "\n".join(lines)
