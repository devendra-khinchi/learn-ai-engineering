from dataclasses import dataclass


@dataclass(frozen=True)
class SentimentAnalyzerSettings:
    project_name: str = "sentiment_analyzer"
    llm_model: str = "openai/gpt-oss-20b"
    nli_classification_model: str = "typeform/distilbert-base-uncased-mnli"
    temperature: float = 0.1
    # seconds to wait before giving up
    request_timeout: float = 10.0
    # automatic retries on temporary failures
    max_retries: int = 2

    # per user message
    max_prompt_tokens: int = 200

    daily_token_limit: int = 10_000

    # Price in $ per 1 million tokens
    input_price: float = 0.05
    output_price: float = 0.08

    system_prompt: str = (
        "You are a professional content analyzer. "
        "Classify given text as Positive, Negative or Neutral. "
        "Answer with exactly one word from those three options."
    )

    # (text, correct label) pairs shown to the model as examples
    few_shot_examples: tuple[tuple[str, str], ...] = (
        ("I absolutely loved that restaurant!", "Positive"),
        ("The wait time was way too long.", "Negative"),
        ("The dishes they serve were average, nothing special.", "Neutral"),
    )

    candidate_labels: tuple[str, str, str] = ("Positive", "Negative", "Neutral")


analyzer_settings = SentimentAnalyzerSettings()
