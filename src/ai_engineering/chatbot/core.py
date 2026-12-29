import logging
from collections.abc import Iterator

import openai

from ai_engineering.chatbot.settings import chatbot_settings as cfg
from ai_engineering.llm import check_prompt_length, make_groq_client, to_app_error
from ai_engineering.usage import UsageTracker

logger = logging.getLogger(__name__)


class Chatbot:
    def __init__(self, client: openai.OpenAI | None = None):
        self.client = client or make_groq_client(cfg.request_timeout, cfg.max_retries)
        self.usage = UsageTracker(
            cfg.project_name, cfg.daily_token_limit, cfg.input_price, cfg.output_price
        )

        self.history = []
        self.summary = ""

    def _build_messages(self) -> list[dict]:
        """Combine the system prompt, the summary and the recent history."""
        system_text = cfg.system_prompt
        if self.summary:
            system_text += f"\n\nSummary of the earlier conversation:\n{self.summary}"
        return [{"role": "system", "content": system_text}, *self.history]

    def summarize_messages(self) -> None:
        """When the history is too long, compress the oldest part into self.summary."""
        if len(self.history) <= cfg.max_history_messages:
            return

        # first N items
        old = self.history[: cfg.messages_to_summarize]
        # everything after
        recent = self.history[cfg.messages_to_summarize :]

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
            self.usage.add(response.usage)

        new_summary = response.choices[0].message.content
        if not new_summary:  # empty answer: keep what we have
            logger.warning("Summary came back empty, keeping old messages")
            return

        self.summary = new_summary
        self.history = recent
        logger.info("Summarized %d old messages", len(old))

    def ask(self, message: str) -> Iterator[str]:
        """Send a message and yield the answer piece by piece"""
        self.usage.check_daily_limit()
        check_prompt_length(message, cfg.max_prompt_tokens)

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
                    self.usage.add(chunk.usage)

            self.history.append({"role": "assistant", "content": response_text})
            completed = True

        except openai.APIError as e:
            raise to_app_error(e) from e
        finally:
            if not completed:
                # drop the unanswered user message
                self.history.pop()

        self.summarize_messages()
