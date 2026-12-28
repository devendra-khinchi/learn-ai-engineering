from dataclasses import replace
from types import SimpleNamespace as NS

import httpx2
import openai
import pytest

from ai_engineering.chatbot import core
from ai_engineering.chatbot.core import (
    Chatbot,
    ChatbotError,
    DailyLimitError,
    PromptTooLongError,
)
from ai_engineering.usage import add_used_today

# -------- helpers: a fake client that never touches the internet --------


def make_chunk(text=None, usage=None):
    choices = [NS(delta=NS(content=text))] if text is not None else []
    return NS(choices=choices, usage=usage)


class FakeCompletions:
    def __init__(self, pieces, error=None):
        self.pieces = pieces
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        if kwargs.get("stream"):
            usage = NS(total_tokens=30, prompt_tokens=20, completion_tokens=10)
            chunks = [make_chunk(p) for p in self.pieces]
            return iter(chunks + [make_chunk(usage=usage)])

        # not streaming = the summary request
        return NS(
            choices=[NS(message=NS(content="SUMMARY"))],
            usage=NS(total_tokens=5, prompt_tokens=4, completion_tokens=1),
        )


def fake_client(pieces=("Hello", " world"), error=None):
    completions = FakeCompletions(list(pieces), error)
    return NS(chat=NS(completions=completions)), completions


@pytest.fixture(autouse=True)
def temp_usage_file(tmp_path, monkeypatch):
    """Never write to the real data/usage.json during tests."""
    monkeypatch.setattr("ai_engineering.usage.USAGE_FILE", tmp_path / "usage.json")


# ----------- tests -----------


def test_ask_streams_answer_and_saves_history():
    client, _ = fake_client()
    bot = Chatbot(client=client)

    # list() runs the generator to the end
    pieces = list(bot.ask("hi"))

    assert pieces == ["Hello", " world"]
    assert bot.history == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello world"},
    ]
    assert bot.total_token == 30


def test_failed_request_removes_user_message():
    error = openai.APIConnectionError(
        request=httpx2.Request("POST", "https://example.com")
    )
    client, _ = fake_client(error=error)
    bot = Chatbot(client=client)

    with pytest.raises(ChatbotError):
        list(bot.ask("hi"))

    assert bot.history == []


def test_stopping_early_removes_user_message():
    client, _ = fake_client()
    bot = Chatbot(client=client)

    gen = bot.ask("hi")
    # get the first piece only
    next(gen)
    # like pressing Ctrl+C in the middle of an answer
    gen.close()

    assert bot.history == []


def test_prompt_too_long(monkeypatch):
    monkeypatch.setattr(core, "cfg", replace(core.cfg, max_prompt_tokens=3))
    client, completions = fake_client()
    bot = Chatbot(client=client)

    with pytest.raises(PromptTooLongError):
        list(bot.ask("this question is much longer than three tokens"))

    # the API was never called
    assert completions.calls == []


def test_daily_limit(monkeypatch):
    monkeypatch.setattr(core, "cfg", replace(core.cfg, daily_token_limit=10))
    add_used_today(core.cfg.project_name, 10)
    client, completions = fake_client()
    bot = Chatbot(client=client)

    with pytest.raises(DailyLimitError):
        list(bot.ask("hi"))

    assert completions.calls == []


def test_old_messages_are_summarized(monkeypatch):
    monkeypatch.setattr(
        core, "cfg", replace(core.cfg, max_history_messages=2, messages_to_summarize=2)
    )
    client, _ = fake_client()
    bot = Chatbot(client=client)

    # history: 2 messages, no summary yet
    list(bot.ask("first"))
    # history: 4 > 2, so the oldest 2 are summarized
    list(bot.ask("second"))

    assert bot.summary == "SUMMARY"
    assert len(bot.history) == 2


def test_cost():
    bot = Chatbot(client=fake_client()[0])
    bot.input_token = 1_000_000
    bot.output_token = 1_000_000

    expected = core.cfg.input_price + core.cfg.output_price
    assert bot.cost == pytest.approx(expected)
