import logging
from dataclasses import dataclass

import openai
from transformers import ZeroShotClassificationPipeline, pipeline

from ai_engineering.errors import AppError
from ai_engineering.llm import check_prompt_length, make_groq_client, to_app_error
from ai_engineering.sentiment_analyzer.settings import analyzer_settings as cfg
from ai_engineering.usage import UsageTracker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SentimentResult:
    label: str
    # the LLM gives no score, so it can be None
    score: float | None = None


class SentimentAnalyzer:
    """It uses LLM model to analyze sentiment of text"""

    def __init__(self, client: openai.OpenAI | None = None):
        self.client = client or make_groq_client(cfg.request_timeout, cfg.max_retries)

        self.usage = UsageTracker(
            cfg.project_name, cfg.daily_token_limit, cfg.input_price, cfg.output_price
        )

    def _build_message(self, text: str) -> list[dict]:
        """Combine the system prompt, the few-shot examples and user text."""
        messages = [{"role": "system", "content": cfg.system_prompt}]
        for example_text, example_label in cfg.few_shot_examples:
            messages.append({"role": "user", "content": example_text})
            messages.append({"role": "assistant", "content": example_label})
        messages.append({"role": "user", "content": text})
        return messages

    def _to_label(self, raw: str | None) -> str:
        """Clean up the model's answer and make sure it is one of our labels."""
        cleaned = (raw or "").strip().strip(".!\"'").capitalize()

        if cleaned not in cfg.candidate_labels:
            raise AppError(f"Unexpected answer from the model: {raw!r}")
        return cleaned

    def analyze(self, message: str) -> SentimentResult:
        """Analyze sentiment of provided user message and return response"""
        self.usage.check_daily_limit()
        check_prompt_length(message, cfg.max_prompt_tokens)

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
                self.usage.add(response.usage)

        except openai.APIError as e:
            raise to_app_error(e) from e

        return SentimentResult(label=self._to_label(response_text))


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
            raise AppError(f"The local classifier failed: {e}") from e
        return SentimentResult(label=result["labels"][0], score=result["scores"][0])
