"""작업 폴더의 .env 를 환경 변수로 읽는다 (이미 있는 변수는 덮어쓰지 않는다). 형식: KEY=VALUE, '#' 줄은 주석."""
from __future__ import annotations

import os
from pathlib import Path


def load_env(path: str | Path = ".env") -> None:
    f = Path(path)
    if not f.is_file():
        return
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.removeprefix("export ").strip()
        os.environ.setdefault(k, v.strip().strip("'\""))
