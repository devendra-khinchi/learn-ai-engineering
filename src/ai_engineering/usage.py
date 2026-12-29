import json
from datetime import date

from ai_engineering.config import DATA_DIR
from ai_engineering.errors import DailyLimitError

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


class UsageTracker:
    """Counts tokens and cost for this run and enforces the daily limit."""

    def __init__(
        self, project: str, daily_limit: int, input_price: float, output_price: float
    ) -> None:
        self.project = project
        self.daily_limit = daily_limit
        self.input_price = input_price
        self.output_price = output_price

        self.total_token = 0
        self.input_token = 0
        self.output_token = 0

    def add(self, usage) -> None:
        """Record the usage numbers from an API response."""
        self.total_token += usage.total_tokens
        self.input_token += usage.prompt_tokens
        self.output_token += usage.completion_tokens
        add_used_today(self.project, usage.total_tokens)

    @property
    def cost(self) -> float:
        return (
            self.input_token * self.input_price + self.output_token * self.output_price
        ) / 1_000_000

    @property
    def used_today(self) -> int:
        return get_used_today(self.project)

    def check_daily_limit(self) -> None:
        used = self.used_today
        if used >= self.daily_limit:
            raise DailyLimitError(
                f"You used {used} tokens today. "
                f"The daily limit is {self.daily_limit}. Come back tomorrow."
            )
