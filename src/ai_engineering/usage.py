import json
from datetime import date

from ai_engineering.config import DATA_DIR

USAGE_FILE = DATA_DIR / "usage.json"


def _read() -> dict:
    if not USAGE_FILE.exists():
        return {}
    try:
        return json.loads(USAGE_FILE.read_text())
    except json.JSONDecodeError:  # file is damaged: start fresh
        return {}


def get_used_today(project: str) -> int:
    """Tokens a project has used today"""
    return _read().get(date.today().isoformat(), {}).get(project, 0)


def add_used_today(project: str, tokens: int) -> None:
    """Add tokens to today's total for a project and save to disk."""
    data = _read()
    # e.g. "2026-12-28"
    today = date.today().isoformat()
    # get it, or create an empty one
    day = data.setdefault(today, {})
    day[project] = day.get(project, 0) + tokens

    # create data/ if missing
    USAGE_FILE.parent.mkdir(exist_ok=True)
    USAGE_FILE.write_text(json.dumps(data, indent=2))
