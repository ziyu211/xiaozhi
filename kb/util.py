"""Small shared helpers."""
from __future__ import annotations

import re
from pathlib import Path


def norm_path(raw: str | Path) -> Path:
    """Accept Windows paths and MSYS/Git Bash paths like /d/data/x."""
    s = str(raw).strip().strip('"').strip("'")
    m = re.match(r"^/([a-zA-Z])/(.*)$", s)
    if m:
        s = m.group(1).upper() + ":/" + m.group(2)
    return Path(s)


def human(n: float) -> str:
    n = float(n or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def human_params(n: float) -> str:
    n = float(n or 0)
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(int(n))
