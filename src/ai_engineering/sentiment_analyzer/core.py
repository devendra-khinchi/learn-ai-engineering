import logging
from dataclasses import dataclass

import openai
import tiktoken
from transformers import ZeroShotClassificationPipeline, pipeline

from ai_engineering.config import settings
from ai_engineering.sentiment_analyzer.settings import analyzer_settings as cfg
from ai_engineering.usage import add_used_today, get_used_today

logger = logging.getLogger(__name__)


class SentimentAnalyzerError(Exception):
    """An expected problem. The message is safe to show to the user."""


class PromptTooLongError(SentimentAnalyzerError):
    pass


class DailyLimitError(SentimentAnalyzerError):
    pass


@dataclass(frozen=True)
class SentimentResult:
    label: str
    # the LLM gives no score, so it can be None
    score: float | None = None


class SentimentAnalyzer:
    """It uses LLM model to analyze sentiment of text"""

    def __init__(self, client: openai.OpenAI | None = None):
        self.client = client or openai.OpenAI(
            api_key=settings.require("groq_api_key"),
            base_url=settings.groq_base_url,
            timeout=cfg.request_timeout,
            max_retries=cfg.max_retries,
        )
        self.encoding = tiktoken.get_encoding("o200k_harmony")

        self.total_token = 0
        self.input_token = 0
        self.output_token = 0

    def _build_message(self, text: str) -> list[dict]:
        """Combine the system prompt, the few-shot examples and user text."""
        messages = [{"role": "system", "content": cfg.system_prompt}]
        for example_text, example_label in cfg.few_shot_examples:
            messages.append({"role": "user", "content": example_text})
            messages.append({"role": "assistant", "content": example_label})
        messages.append({"role": "user", "content": text})
        return messages

    def _add_usage(self, usage) -> None:
        self.total_token += usage.total_tokens
        self.input_token += usage.prompt_tokens
        self.output_token += usage.completion_tokens
        add_used_today(cfg.project_name, usage.total_tokens)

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

    def _to_label(self, raw: str | None) -> str:
        """Clean up the model's answer and make sure it is one of our labels."""
        cleaned = (raw or "").strip().strip(".!\"'").capitalize()

        if cleaned not in cfg.candidate_labels:
            raise SentimentAnalyzerError(f"Unexpected answer from the model: {raw!r}")
        return cleaned

    def analyze(self, message: str) -> SentimentResult:
        """Analyze sentiment of provided user message and return response"""
        self._check_limits(message)

        try:
            response = self.client.chat.completions.create(
                model=cfg.llm_model,
                messages=self._build_message(message),
                temperature=cfg.temperature,
            )

            response_text = ""
            if response.choices:
                response_text = response.choices[0].message.content
            if response.usage:
                self._add_usage(response.usage)

        except openai.AuthenticationError as e:
            raise SentimentAnalyzerError(
                "Your API key was rejected. Check GROQ_API_KEY in .env."
            ) from e
        except openai.RateLimitError as e:
            raise SentimentAnalyzerError(
                "Rate limit reached. Wait a bit and try again."
            ) from e
        except openai.APIConnectionError as e:
            raise SentimentAnalyzerError(
                "Could not reach the server. Check your internet."
            ) from e
        except openai.APIError as e:
            raise SentimentAnalyzerError(f"The API returned an error: {e}") from e

        return SentimentResult(label=self._to_label(response_text))

    @property
    def cost(self) -> float:
        return (
            self.input_token * cfg.input_price + self.output_token * cfg.output_price
        ) / 1_000_000

    @property
    def used_today(self) -> int:
        return get_used_today(cfg.project_name)


class SentimentClassifierUsingNLI:
    """It uses NLI(Natural Language Inference) - DistilBERT(Zero shot model) classifier from huggingface"""

    def __init__(self, classifier: ZeroShotClassificationPipeline | None = None):
        # Not loaded yet. It will be created the first time it is needed.
        self._classifier = classifier

    @property
    def classifier(self) -> ZeroShotClassificationPipeline:
        """Load the model on first use, then reuse it."""
        if self._classifier is None:
            logger.info("Loading NLI model %s ...", cfg.nli_classification_model)
            self._classifier = pipeline(
                "zero-shot-classification", model=cfg.nli_classification_model
            )
        return self._classifier

    def classify(self, text: str) -> SentimentResult:
        try:
            result = self.classifier(text, list(cfg.candidate_labels))
        except Exception as e:
            raise SentimentAnalyzerError(f"The local classifier failed: {e}") from e
        return SentimentResult(label=result["labels"][0], score=result["scores"][0])
