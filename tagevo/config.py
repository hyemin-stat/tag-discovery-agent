"""공통 설정: 원본 데이터 폴더와 결과·캐시 폴더.

환경 변수
  TAGEVO_SOURCE_DIR  transactions.parquet / articles.parquet 가 있는 폴더 (기본 ./data/hm)
  TAGEVO_OUT_DIR     결과·캐시를 쓰는 폴더 (기본 ./outputs/hm)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_source_dir() -> Path:
    return Path(os.environ.get("TAGEVO_SOURCE_DIR", "./data/hm")).expanduser()


def _default_out_dir() -> Path:
    return Path(os.environ.get("TAGEVO_OUT_DIR", "./outputs/hm")).expanduser()


@dataclass
class Config:
    source_dir: Path = field(default_factory=_default_source_dir)
    out_dir: Path = field(default_factory=_default_out_dir)
    seed: int = 42
