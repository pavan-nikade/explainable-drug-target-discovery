"""Release provenance: every CTD file used for training or evaluation must carry
its own report date.

CTD exports begin with a '# Report created: <date>' line. A file without it cannot
be dated, so it cannot be placed in a time-ordered split with confidence. The
pipeline refuses such files unless DTD_ALLOW_UNDATED=1 is set (used only by tests
that build small synthetic releases).
"""

from __future__ import annotations

import os
from pathlib import Path

REPORT_PREFIX = "# Report created:"


def report_date(path: Path) -> str | None:
    """The 'Report created' date from the file's comment block, or None."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            if line.startswith(REPORT_PREFIX):
                return line[len(REPORT_PREFIX):].strip()
    return None


def require_dated(raw_dir: Path) -> dict[str, str]:
    """Return {file name: report date} for every CSV in raw_dir, or raise if any is undated."""
    if os.environ.get("DTD_ALLOW_UNDATED") == "1":
        return {}
    dates, undated = {}, []
    for path in sorted(Path(raw_dir).glob("*.csv")):
        date = report_date(path)
        if date is None:
            undated.append(path.name)
        else:
            dates[path.name] = date
    if undated:
        raise ValueError(
            f"Undated CTD files in {raw_dir}: {undated}. Each file must come with its "
            "'# Report created' header so the release can be verified. Replace them with "
            "the original downloads."
        )
    return dates
