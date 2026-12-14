"""작업 폴더의 .env 를 환경 변수로 읽는다."""
from __future__ import annotations

import os
from pathlib import Path


def load_env(path: str | Path = ".env") -> None:
    """KEY=VALUE 줄을 환경 변수로 넣는다. 이미 있는 변수는 덮어쓰지 않고, '#' 로 시작하는 줄은 건너뛴다."""
    file = Path(path)
    if not file.is_file():
        return
    for line in file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        os.environ.setdefault(key, value.strip().strip("'\""))
