from functools import cache

import openai
import tiktoken

from ai_engineering.config import settings
from ai_engineering.errors import AppError, PromptTooLongError


def make_groq_client(timeout: float, max_retries: int) -> openai.OpenAI:
    return openai.OpenAI(
        api_key=settings.require("groq_api_key"),
        base_url=settings.groq_base_url,
        timeout=timeout,
        max_retries=max_retries,
    )


@cache
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_harmony")


def check_prompt_length(text: str, max_tokens: int) -> None:
    count = len(_encoding().encode(text))
    if count > max_tokens:
        raise PromptTooLongError(
            f"Your prompt has {count} tokens; "
            f"the limit is {max_tokens}. Try a shorter one, please."
        )


def to_app_error(error: openai.APIError) -> AppError:
    """Turn a technical API error into a friendly one."""
    if isinstance(error, openai.AuthenticationError):
        return AppError("Your API key was rejected. Check GROQ_API_KEY in .env.")
    if isinstance(error, openai.RateLimitError):
        return AppError("Rate limit reached. Wait a bit and try again.")
    if isinstance(error, openai.APIConnectionError):
        return AppError("Could not reach the server. Check your internet.")
    return AppError(f"The API returned an error: {error}")
