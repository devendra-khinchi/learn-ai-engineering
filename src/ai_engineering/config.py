import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    # Secrets: optional here, checked later with require()
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    hf_token: str | None = os.getenv("HF_TOKEN")
    tavily_api_key: str | None = os.getenv("TAVILY_API_KEY")
    database_url: str | None = os.getenv("DATABASE_URL")
    log_level: str = os.getenv("LOG_LEVEL", "WARNING")

    # Shared, non-secret values
    groq_base_url: str = "https://api.groq.com/openai/v1"

    def require(self, name: str) -> str:
        """Returns a setting, or stop with a clear error if it's missing."""
        value = getattr(self, name)
        if not value:
            raise ValueError(f"{name.upper()} is not set. Add it to your .env file.")
        return value


settings = Settings()
