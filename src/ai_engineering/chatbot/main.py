from ai_engineering.chatbot.core import Chatbot
from ai_engineering.chatbot.settings import chatbot_settings as cfg
from ai_engineering.errors import AppError, DailyLimitError
from ai_engineering.logging_setup import setup_logging


def print_report(bot: Chatbot) -> None:
    print("Summary:", bot.summary or "(None)")
    for message in bot.history:
        print(message)

    print(f"Consumed tokens: {bot.usage.total_token}")
    print(f"Price: $ {bot.usage.cost:.6f}")
    print(f"Used today: {bot.usage.used_today} / {cfg.daily_token_limit}")


def run_cli(bot: Chatbot) -> None:
    while True:
        user_input = input('Ask something(type "q" to stop)...\n').strip()

        if user_input.lower() == "q":
            print("Good luck.")
            break
        if not user_input:
            continue

        try:
            for piece in bot.ask(user_input):
                print(piece, end="", flush=True)
            print()
        except DailyLimitError as e:
            print(e)
            break
        except AppError as e:
            print(f"\n[error] {e}")


def main():
    setup_logging()
    try:
        bot = Chatbot()
    except ValueError as e:
        raise SystemExit(f"Error: {e}") from e

    try:
        run_cli(bot)
    except (KeyboardInterrupt, EOFError):  # Ctrl+C or Ctrl+D
        print("\nBye.")
    finally:
        print_report(bot)


if __name__ == "__main__":
    main()
