import openai
import tiktoken

from ai_engineering.chatbot.settings import chatbot_settings as cfg
from ai_engineering.config import settings
from ai_engineering.usage import add_used_today, get_used_today


class Chatbot:
    def __init__(self):
        self.client = openai.OpenAI(
            api_key=settings.require("groq_api_key"),
            base_url=settings.groq_base_url,
            timeout=cfg.request_timeout,
            max_retries=cfg.max_retries
        )

        # only user and assistant messages
        self.history = []
        # short text about older parts of the conversation
        self.summary = ""

        self.total_token = 0
        self.input_token = 0
        self.output_token = 0

    def _build_messages(self) -> list[dict]:
        """Combine the system prompt, the summary and the recent history."""
        system_text = cfg.system_prompt
        if self.summary:
            system_text += f"\n\nSummary of the earlier conversation:\n{self.summary}"
        return [
            {"role": "system", "content": system_text},
            *self.history
        ]

    def summarize_messages(self) -> None:
        """When the history is too long, compress the oldest part into self.summary."""
        if len(self.history) <= cfg.max_history_messages:
            return

        # first N items
        old = self.history[:cfg.messages_to_summarize]
        # everything after
        recent = self.history[cfg.messages_to_summarize:]

        old_text = "\n".join(f"{m['role']}: {m['content']}" for m in old)

        try:
            response = self.client.chat.completions.create(
                model=cfg.model,
                messages=[
                    {
                        "role": "system",
                        "content": cfg.summary_prompt
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Previous summary:\n{self.summary or '(none)'}\n\n"
                            f"New messages:\n{old_text}"
                        )
                    }
                ],
                temperature=cfg.summary_temperature,
                max_completion_tokens=cfg.max_completion_tokens
            )
        except openai.APIError:
            print("(Summarization skipped, will try again later.)")
            return

        if response.usage:
            self._add_usage(response.usage)

        new_summary = response.choices[0].message.content
        if not new_summary:  # empty answer: keep what we have
            return

        self.summary = new_summary
        self.history = recent
        print("(Older messages were summarized.)")

    def _fail(self, text: str) -> None:
        """Show an error and undo the user message we just added."""
        print(f"\n[error] {text}")
        self.history.pop()  # remove the last item of the list

    def _add_usage(self, usage) -> None:
        self.total_token += usage.total_tokens
        self.input_token += usage.prompt_tokens
        self.output_token += usage.completion_tokens
        add_used_today(cfg.project_name, usage.total_tokens)

    def bot(self, message: str) -> None:
        self.history.append({
            "role": "user",
            "content": message
        })
        try:
            response = self.client.chat.completions.create(
                model=cfg.model,
                messages=self._build_messages(),
                max_completion_tokens=cfg.max_completion_tokens,
                temperature=cfg.temperature,
                stream=True,
                stream_options={"include_usage": True},
            )

            response_text = ""

            for chunk in response:
                if chunk.choices:
                    chunk_content = chunk.choices[0].delta.content
                    if chunk_content:
                        print(chunk_content, end="", flush=True)
                        response_text += chunk_content

                if chunk.usage:
                    self._add_usage(chunk.usage)
            print()

        except openai.AuthenticationError:
            self._fail("Your API key was rejected. Check GROQ_API_KEY in .env.")
            return
        except openai.RateLimitError:
            self._fail("Rate limit reached. Wait a bit and try again.")
            return
        except openai.APIConnectionError:
            self._fail("Could not reach the server. Check your internet.")
            return
        except openai.APIError as e:
            self._fail(f"The API returned an error: {e}")
            return

        self.history.append({
            "role": "assistant",
            "content": response_text
        })

        self.summarize_messages()

    def chat(self) -> None:
        encoding = tiktoken.get_encoding("o200k_harmony")
        while True:
            user_input = input(
                "Ask something(type \"q\" to stop)...\n").strip()

            if user_input.lower() == "q":
                print("Good luck.")
                break

            if not user_input:
                continue

            used_today = get_used_today(cfg.project_name)
            if used_today >= cfg.daily_token_limit:
                print(
                    f"You used {used_today} tokens today. "
                    f"The daily limit is {cfg.daily_token_limit}. Come back tomorrow."
                )
                break

            token_count = len(encoding.encode(user_input))
            if token_count > cfg.max_prompt_tokens:
                print(
                    f"Your prompt has {token_count} tokens; "
                    f"the limit is {cfg.max_prompt_tokens}. Try a shorter one, please."
                )
                continue

            self.bot(user_input)

    def report(self) -> None:
        print("Summary:", self.summary or "(none)")
        for message in self.history:
            print(message)

        print(f"Consumed tokens: {self.total_token}")

        price = (self.input_token*cfg.input_price +
                 self.output_token*cfg.output_price) / 1_000_000
        print(f"Price: $ {price:.6f}")
        print(
            f"Used today: {get_used_today(cfg.project_name)} / {cfg.daily_token_limit}")


def main():
    chatbot = Chatbot()
    try:
        chatbot.chat()
    except (KeyboardInterrupt, EOFError):   # Ctrl+C or Ctrl+D
        print("\nBye.")
    finally:
        chatbot.report()


if __name__ == "__main__":
    main()
