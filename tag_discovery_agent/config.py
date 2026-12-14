"""원본 데이터 폴더와 결과·캐시 폴더.

환경 변수
    TDA_SOURCE_DIR   transactions.parquet, articles.parquet 가 있는 폴더 (기본 ./data/movies)
    TDA_OUT_DIR      결과와 캐시를 쓰는 폴더 (기본 ./outputs/movies)
"""
from __future__ import annotations

import os
from pathlib import Path


def source_dir() -> Path:
    """원본 데이터 폴더."""
    return Path(os.environ.get("TDA_SOURCE_DIR", "./data/movies")).expanduser()


def out_dir() -> Path:
    """결과와 캐시를 쓰는 폴더."""
    return Path(os.environ.get("TDA_OUT_DIR", "./outputs/movies")).expanduser()
