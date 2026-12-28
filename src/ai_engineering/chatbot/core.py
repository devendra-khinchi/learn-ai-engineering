import logging
from collections.abc import Iterator

import openai
import tiktoken

from ai_engineering.chatbot.settings import chatbot_settings as cfg
from ai_engineering.config import settings
from ai_engineering.usage import add_used_today, get_used_today

logger = logging.getLogger(__name__)


class ChatbotError(Exception):
    """An expected problem. The message is safe to show to the user."""


class PromptTooLongError(ChatbotError):
    pass


class DailyLimitError(ChatbotError):
    pass


class Chatbot:
    def __init__(self, client: openai.OpenAI | None = None):
        self.client = client or openai.OpenAI(
            api_key=settings.require("groq_api_key"),
            base_url=settings.groq_base_url,
            timeout=cfg.request_timeout,
            max_retries=cfg.max_retries,
        )
        self.encoding = tiktoken.get_encoding("o200k_harmony")

        self.history = []
        self.summary = ""
        self.total_token = 0
        self.input_token = 0
        self.output_token = 0

    def _build_messages(self) -> list[dict]:
        """Combine the system prompt, the summary and the recent history."""
        system_text = cfg.system_prompt
        if self.summary:
            system_text += f"\n\nSummary of the earlier conversation:\n{self.summary}"
        return [{"role": "system", "content": system_text}, *self.history]

    def _add_usage(self, usage) -> None:
        self.total_token += usage.total_tokens
        self.input_token += usage.prompt_tokens
        self.output_token += usage.completion_tokens
        add_used_today(cfg.project_name, usage.total_tokens)

    def summarize_messages(self) -> None:
        """When the history is too long, compress the oldest part into self.summary."""
        if len(self.history) <= cfg.max_history_messages:
            return

        # first N items
        old = self.history[: cfg.messages_to_summarize]
        # everything after
        recent = self.history[cfg.messages_to_summarize:]

        old_text = "\n".join(f"{m['role']}: {m['content']}" for m in old)

        try:
            response = self.client.chat.completions.create(
                model=cfg.model,
                messages=[
                    {"role": "system", "content": cfg.summary_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Previous summary:\n{self.summary or '(none)'}\n\n"
                            f"New messages:\n{old_text}"
                        ),
                    },
                ],
                temperature=cfg.summary_temperature,
                max_completion_tokens=cfg.max_completion_tokens,
            )
        except openai.APIError as e:
            logger.warning("Summarization failed, will retry later: %s", e)
            return

        if response.usage:
            self._add_usage(response.usage)

        new_summary = response.choices[0].message.content
        if not new_summary:  # empty answer: keep what we have
            logger.warning("Summary came back empty, keeping old messages")
            return

        self.summary = new_summary
        self.history = recent
        logger.info("Summarized %d old messages", len(old))

    def _check_limits(self, message: str) -> None:
        if self.used_today >= cfg.daily_token_limit:
            raise DailyLimitError(
                f"You used {self.used_today} tokens today. "
                f"The daily limit is {cfg.daily_token_limit}. Come back tomorrow."
            )

        token_count = len(self.encoding.encode(message))
        if token_count > cfg.max_prompt_tokens:
            raise PromptTooLongError(
                f"Your prompt has {token_count} tokens; "
                f"the limit is {cfg.max_prompt_tokens}. Try a shorter one, please."
            )

    def ask(self, message: str) -> Iterator[str]:
        """Send a message and yield the answer piece by piece"""
        self._check_limits(message)

        self.history.append({"role": "user", "content": message})
        completed = False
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
                    piece = chunk.choices[0].delta.content
                    if piece:
                        response_text += piece
                        yield piece
                if chunk.usage:
                    self._add_usage(chunk.usage)

            self.history.append(
                {"role": "assistant", "content": response_text})
            completed = True

        except openai.AuthenticationError as e:
            raise ChatbotError(
                "Your API key was rejected. Check GROQ_API_KEY in .env."
            ) from e
        except openai.RateLimitError as e:
            raise ChatbotError(
                "Rate limit reached. Wait a bit and try again.") from e
        except openai.APIConnectionError as e:
            raise ChatbotError(
                "Could not reach the server. Check your internet."
            ) from e
        except openai.APIError as e:
            raise ChatbotError(f"The API returned an error: {e}") from e
        finally:
            if not completed:
                # drop the unanswered user message
                self.history.pop()

        self.summarize_messages()

    @property
    def cost(self) -> float:
        return (
            self.input_token * cfg.input_price + self.output_token * cfg.output_price
        ) / 1_000_000

    @property
    def used_today(self) -> int:
        return get_used_today(cfg.project_name)
