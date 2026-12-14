"""실험에 쓰는 고객 분할과 평가 집합을 만든다 (LLM 호출 없음).

실행: python scripts/setup_sets.py
  먼저 `python -m tag_discovery_agent.feature_baseline_v1` 로 기준선 features 를 만들어 둔다.
  데이터 폴더는 TDA_SOURCE_DIR(기본 ./data/movies), 결과 폴더는 TDA_OUT_DIR(기본 ./outputs/movies).

만드는 순서 (뒤의 집합이 앞의 집합 고객을 빼고 뽑으므로 순서를 바꾸면 안 된다):
  1. holdout_y1     고객별 구매 기록을 이력과 정답으로 나눈 분할
  2. 개발용 집합 3개
       dev1000      분석용 집합과 final2000 에서 뺄 고객 1,000명
       확인용       fix2000 에서 뺄 고객 500명
       분석용       agent 가 실패 사례를 뽑아 보는 고객 300명 (dev1000 고객 제외)
  3. final2000      최종 확인용 고객 2,000명 (dev1000·분석용 고객 제외)
  4. fix2000        후보 프롬프트를 채점하는 고정 평가. 인기 상품 2,000개 (분석용·확인용·final2000 고객 제외)

이미 만든 집합은 다시 뽑지 않고 저장된 파일을 읽는다.
"""
from tag_discovery_agent import auc_eval, config, dev, devsets, fixed_eval, tag_llm
from tag_discovery_agent import content_rec_eval_v3 as rec_eval


def show_settings() -> None:
    """데이터·결과 폴더와 기간을 출력한다."""
    print(f"데이터 {config.source_dir()} | 결과 {config.out_dir()} | 기간 {' ~ '.join(rec_eval.YEAR1)}")


def make_split() -> None:
    """고객별 구매 기록을 이력과 정답으로 나눈다 (holdout_y1)."""
    split = rec_eval.load_split()
    n_history = (split.role == "hist").sum()
    n_truth = (split.role == "truth").sum()
    print(f"holdout_y1: 고객 {split.customer_id.nunique()}, 이력 {n_history}, 정답 {n_truth}")


def make_dev_sets() -> None:
    """개발용 집합 3개를 만든다. 분석용이 dev1000 고객을 빼고 뽑으므로 dev1000 을 먼저 만든다."""
    dev1000 = dev.make_dev(**devsets.DEV_1000_SPEC)
    check = dev.make_dev(**devsets.C_SPEC)
    analysis = dev.make_dev(**devsets.A_SPEC)

    # 다른 모듈은 폴더 이름으로 집합을 찾으므로, 이름이 어긋나면 여기서 멈춘다
    assert dev1000["dir"].endswith(devsets.DEV_1000)
    assert check["dir"].endswith(devsets.DEV_C)
    assert analysis["dir"].endswith(devsets.DEV_A)

    for name, spec in [("dev1000", dev1000), ("확인용", check), ("분석용", analysis)]:
        print(f"{name}: 고객 {len(spec['customers'])}, 상품 {len(spec['codes'])} (고객이 산 상품 {spec['n_own_codes']})")


def make_final_set() -> None:
    """최종 확인용 집합을 만든다 (final2000)."""
    final = auc_eval.make_set()
    print(f"final2000: 고객 {len(final['customers'])}, tag 가 필요한 상품 {final['n_codes']}")


def make_fixed_set() -> None:
    """후보 프롬프트를 채점할 고정 평가 집합을 만든다 (fix2000)."""
    fixed = fixed_eval.make_set()
    task = fixed_eval.load_task()
    n_truth = sum(len(truth) for _, truth, _ in task["rows"].values())
    print(f"fix2000: 고객 {len(fixed['customers'])}, 상품 {len(fixed['codes'])}, 정답 {n_truth}")


def show_prompt_inputs() -> None:
    """tag 를 만들 수 있는 상품 수와 출발 프롬프트 id 를 출력한다."""
    print(f"tag 생성 대상 상품 {len(tag_llm.product_inputs())}, v0 prompt_id {tag_llm.prompt_id(tag_llm.PROMPT_V0)}")


def main() -> None:
    """집합을 순서대로 만든다."""
    show_settings()
    make_split()
    make_dev_sets()
    make_final_set()
    make_fixed_set()
    show_prompt_inputs()


if __name__ == "__main__":
    main()
