from dataclasses import replace
from types import SimpleNamespace as NS

import httpx2
import openai
import pytest

from ai_engineering.sentiment_analyzer import core
from ai_engineering.sentiment_analyzer.core import (
    DailyLimitError,
    PromptTooLongError,
    SentimentAnalyzer,
    SentimentAnalyzerError,
    SentimentClassifierUsingNLI,
    SentimentResult,
)
from ai_engineering.usage import add_used_today


def fake_client(answer="Positive", error=None):
    """A client that never touches the internet. Remembers every call."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if error:
            raise error
        return NS(
            choices=[NS(message=NS(content=answer))],
            usage=NS(total_tokens=30, prompt_tokens=20, completion_tokens=10),
        )

    client = NS(chat=NS(completions=NS(create=create)))
    return client, calls


# ---------- LLM analyzer --------------


def test_analyze_returns_label_and_counts_tokens():
    client, _ = fake_client("Positive")
    analyzer = SentimentAnalyzer(client=client)

    assert analyzer.analyze("I love it") == SentimentResult(label="Positive")
    assert analyzer.total_token == 30


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("positive", "Positive"),
        (" Negative. ", "Negative"),
        ("NEUTRAL!", "Neutral"),
    ],
)
def test_answer_is_cleaned_up(raw, expected):
    analyzer = SentimentAnalyzer(client=fake_client(raw)[0])
    assert analyzer.analyze("text").label == expected


@pytest.mark.parametrize("raw", ["I think it is positive", "", None])
def test_unexpected_answer_raises(raw):
    analyzer = SentimentAnalyzer(client=fake_client(raw)[0])
    with pytest.raises(SentimentAnalyzerError):
        analyzer.analyze("text")


def test_connection_error_becomes_friendly_error():
    error = openai.APIConnectionError(
        request=httpx2.Request("POST", "https://example.com")
    )
    analyzer = SentimentAnalyzer(client=fake_client(error=error)[0])

    with pytest.raises(SentimentAnalyzerError):
        analyzer.analyze("text")


def test_few_shot_examples_are_sent():
    client, calls = fake_client()
    SentimentAnalyzer(client=client).analyze("my text")

    messages = calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[-1] == {"role": "user", "content": "my text"}
    assert len(messages) == 2 + 2 * len(core.cfg.few_shot_examples)


def test_prompt_too_long(monkeypatch):
    monkeypatch.setattr(core, "cfg", replace(core.cfg, max_prompt_tokens=3))
    client, calls = fake_client()

    with pytest.raises(PromptTooLongError):
        SentimentAnalyzer(client=client).analyze(
            "this text is much longer than three tokens"
        )

    # the API was never called
    assert calls == []


def test_daily_limit(monkeypatch):
    monkeypatch.setattr(core, "cfg", replace(core.cfg, daily_token_limit=10))
    add_used_today(core.cfg.project_name, 10)
    client, calls = fake_client()

    with pytest.raises(DailyLimitError):
        SentimentAnalyzer(client=client).analyze("text")

    assert calls == []


# ------------- local NLI classifier --------------


def test_classifier_returns_best_label_and_score():
    def fake_pipeline(text, labels):
        return {
            "labels": ["Negative", "Neutral", "Positive"],
            "scores": [0.7, 0.2, 0.1],
        }

    classifier = SentimentClassifierUsingNLI(classifier=fake_pipeline)
    assert classifier.classify("bad") == SentimentResult("Negative", 0.7)


def test_classifier_failure_becomes_friendly_error():
    def broken_pipeline(text, labels):
        raise RuntimeError("out of memory")

    classifier = SentimentClassifierUsingNLI(classifier=broken_pipeline)
    with pytest.raises(SentimentAnalyzerError):
        classifier.classify("text")


def test_model_is_loaded_lazily_and_only_once(monkeypatch):
    loads = []

    def fake_load(task, model):
        loads.append(model)
        return lambda text, labels: {
            "labels": ["Positive", "Negative", "Neutral"],
            "scores": [0.8, 0.1, 0.1],
        }

    monkeypatch.setattr(core, "pipeline", fake_load)

    classifier = SentimentClassifierUsingNLI()
    # creating the object loads nothing
    assert loads == []

    classifier.classify("one")
    classifier.classify("two")
    # loaded once, then reused
    assert len(loads) == 1
