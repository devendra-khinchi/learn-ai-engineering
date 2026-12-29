from types import SimpleNamespace as NS

import httpx2
import openai
import pytest

from ai_engineering.errors import AppError, DailyLimitError, PromptTooLongError
from ai_engineering.llm import check_prompt_length, to_app_error
from ai_engineering.usage import UsageTracker, add_used_today


def make_tracker(limit=100):
    return UsageTracker("test", daily_limit=limit, input_price=1.0, output_price=2.0)


def test_tracker_adds_tokens_and_cost():
    tracker = make_tracker()
    tracker.add(NS(total_tokens=30, prompt_tokens=20, completion_tokens=10))

    assert tracker.total_token == 30
    assert tracker.used_today == 30
    assert tracker.cost == pytest.approx((20 * 1.0 + 10 * 2.0) / 1_000_000)


def test_tracker_blocks_after_daily_limit():
    tracker = make_tracker(limit=50)
    tracker.check_daily_limit()  # nothing used yet: fine

    add_used_today("test", 50)
    with pytest.raises(DailyLimitError):
        tracker.check_daily_limit()


def test_projects_have_separate_totals():
    add_used_today("other_project", 10)
    assert make_tracker().used_today == 0


def test_prompt_length():
    check_prompt_length("hi", max_tokens=5)  # fine
    with pytest.raises(PromptTooLongError):
        check_prompt_length("word " * 50, max_tokens=5)


def test_api_error_becomes_friendly_error():
    request = httpx2.Request("POST", "https://example.com")
    error = to_app_error(openai.APIConnectionError(request=request))

    assert isinstance(error, AppError)
    assert "internet" in str(error)
