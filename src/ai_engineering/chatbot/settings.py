from dataclasses import dataclass


@dataclass(frozen=True)
class ChatbotSettings:
    project_name: str = "chatbot"
    model: str = "openai/gpt-oss-20b"
    temperature: float = 0.7
    max_completion_tokens: int = 1000
    # seconds to wait before giving up
    request_timeout: float = 10.0
    # automatic retries on temporary failures
    max_retries: int = 2

    # per user message
    max_prompt_tokens: int = 200

    daily_token_limit: int = 10_000

    # summarize when history is longer than this
    max_history_messages: int = 10
    # how many old messages to compress (keep it even)
    messages_to_summarize: int = 6
    # low = more faithful summary
    summary_temperature: float = 0.2

    # Price in $ per 1 million tokens
    input_price: float = 0.05
    output_price: float = 0.08

    system_prompt: str = (
        "You are helpful assistant. Your name is dev_bot. "
        "In your first response introduce yourself. "
        "Keep answers short and concise."
    )

    summary_prompt: str = (
        "Summarize the conversation concisely. "
        "Keep key facts, names and decisions."
    )


chatbot_settings = ChatbotSettings()
