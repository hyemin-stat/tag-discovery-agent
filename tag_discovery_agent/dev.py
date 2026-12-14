"""개발용 집합: 고객 일부와 상품 일부만 뽑아, 적은 tag 로 추천을 돌려 볼 수 있게 한다.

집합 하나 = 고객 n_cust 명 + 상품 n_codes 개 (고객들이 산 상품 전부 + 무작위 상품)
저장: <TDA_OUT_DIR>/tag_llm/cache_v2/dev/<집합 해시>/<dev_id>/spec.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import content_rec_eval_v3 as rec_eval
from . import cache, tag_llm


@cache.memoize_inputs(lambda: (cache.source_stamp(), rec_eval.split_key()))
def dev_dir(dev_id: str) -> Path:
    """집합의 폴더."""
    key = cache.digest({"split": rec_eval.split_key(),
                        "codes": sorted(tag_llm.articles().product_code.unique().tolist()),
                        "implementation": cache.implementation(make_dev), "numpy": np.__version__})
    return tag_llm.root() / "dev" / key / dev_id


def load_spec(dev_id: str) -> dict:
    """이미 만든 집합의 고객과 상품 목록."""
    return json.loads((dev_dir(dev_id) / "spec.json").read_text())


def make_dev(n_cust: int, n_codes: int, seed: int = 7, exclude_devs: tuple[str, ...] = ()) -> dict:
    """집합을 만든다. 이미 있으면 저장된 것을 읽는다.

    Args:
        n_cust: 고객 수.
        n_codes: 상품 수. 고객들이 산 상품이 이보다 적으면 무작위 상품으로 채운다.
        seed: 고객과 상품을 뽑는 seed.
        exclude_devs: 고객이 겹치면 안 되는 다른 집합의 id.

    Returns:
        spec.json 의 내용과 폴더 경로(dir).
    """
    dev_id = f"c{n_cust}_p{n_codes}_s{seed}" + ("_x" + "-".join(exclude_devs) if exclude_devs else "")
    folder = dev_dir(dev_id)
    if (folder / "spec.json").exists():
        return load_spec(dev_id) | {"dir": str(folder)}

    rng = np.random.default_rng(seed)
    excluded = {customer for other in exclude_devs for customer in load_spec(other)["customers"]}
    candidates = np.array(sorted(rec_eval.evaluable_customers() - excluded))
    customers = sorted(rng.choice(candidates, n_cust, replace=False).tolist())

    split = rec_eval.load_split()
    own = set(split[split.customer_id.isin(customers)].code)
    others = np.array(sorted(set(tag_llm.product_inputs().product_code) - own))
    extra = rng.choice(others, n_codes - len(own), replace=False).tolist() if n_codes > len(own) else []

    spec = {
        "split": "holdout_y1",
        "n_cust": n_cust,
        "seed": seed,
        "exclude_devs": list(exclude_devs),
        "customers": customers,
        "codes": sorted(own | set(extra)),
        "n_own_codes": len(own),
        "n_extra_codes": len(extra),
    }
    folder.mkdir(parents=True, exist_ok=True)
    cache.write_json(folder / "spec.json", spec)
    return spec | {"dir": str(folder)}
