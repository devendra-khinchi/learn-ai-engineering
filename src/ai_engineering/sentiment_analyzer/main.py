from collections.abc import Callable

from ai_engineering.errors import AppError
from ai_engineering.logging_setup import setup_logging
from ai_engineering.sentiment_analyzer.core import (
    SentimentAnalyzer,
    SentimentClassifierUsingNLI,
    SentimentResult,
)
from ai_engineering.sentiment_analyzer.settings import analyzer_settings as cfg


def print_report(analyzer: SentimentAnalyzer) -> None:
    print(f"Consumed tokens: {analyzer.usage.total_token}")
    print(f"Price: $ {analyzer.usage.cost:.6f}")
    print(f"Used today: {analyzer.usage.used_today} / {cfg.daily_token_limit}")


def show(name: str, method: Callable[[str], SentimentResult], text: str) -> None:
    """Run one analyzer and print it's result, or it's error"""
    try:
        result = method(text)
    except AppError as e:
        print(f"{name:<5}: [error] {e}")
        return

    score = f" ({result.score:.2f})" if result.score is not None else ""
    print(f"{name:<5}: {result.label}{score}")


def run_cli(
    analyzer: SentimentAnalyzer, classifier: SentimentClassifierUsingNLI
) -> None:
    while True:
        user_input = input(
            "Type any text to analyze its sentiment (q to quit)...\n"
        ).strip()

        if user_input.lower() == "q":
            print("Good luck.")
            break
        if not user_input:
            continue

        show("LLM", analyzer.analyze, user_input)
        show("NLI", classifier.classify, user_input)


def main():
    setup_logging()
    try:
        analyzer = SentimentAnalyzer()
    except ValueError as e:  # for example, the API key is missing
        raise SystemExit(f"Error: {e}") from e
    classifier = SentimentClassifierUsingNLI()

    try:
        run_cli(analyzer, classifier)
    except (KeyboardInterrupt, EOFError):  # Ctrl+C or Ctrl+D
        print("\nBye.")
    finally:
        print_report(analyzer)


if __name__ == "__main__":
    main()
