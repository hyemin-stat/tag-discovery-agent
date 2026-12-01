"""개발용 고객 집합 이름과, 그 집합에서 프롬프트의 순위표를 준비하는 함수.

DEV_A  실패 사례 분석용 (고객 300명, 확인용 고객과 겹치지 않게 뽑는다)
DEV_C  확인용 (고객 500명). 고정 평가 집합(fixed_eval)은 이 고객들을 뺀 나머지에서 만든다
"""
from __future__ import annotations

from . import tag_llm as TL
from .dev import dev_dir, run_dev

A_SPEC = dict(n_cust=300, n_codes=4000, seed=8, exclude_devs=("c1000_p10000_s7",))
C_SPEC = dict(n_cust=500, n_codes=5000, seed=7, exclude_devs=())
DEV_A = "c300_p4000_s8_xc1000_p10000_s7"
DEV_C = "c500_p5000_s7"


def prompt_of(pid: str) -> str:
    return (TL.root() / pid / "prompt.txt").read_text()


def ensure_evaluated(dev_spec: dict, dev_id: str, pid: str) -> None:
    """그 dev 에서 pid 의 순위표가 없으면 평가한다 (tag 캐시 재사용)."""
    if not (dev_dir(dev_id) / pid / "truth_table.parquet").exists():
        print(f"[devsets] {dev_id} 에서 {pid} 평가", flush=True)
        run_dev(prompt_of(pid), workers=TL.WORKERS, **dev_spec)
