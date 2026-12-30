from dataclasses import dataclass
from pathlib import Path

from ai_engineering.config import DATA_DIR


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # how many results to show
    top_k: int = 2
    # ignore matches below this similarity (1 = same meaning, ~0 = unrelated)
    min_score: float = 0.3

    # one text per line
    texts_file: Path = DATA_DIR / "sentences.txt"


embedding_settings = EmbeddingSettings()
