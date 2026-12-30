import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sentence_transformers import SentenceTransformer, util

from ai_engineering.embedding.settings import embedding_settings as cfg
from ai_engineering.errors import AppError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    text: str
    score: float


def load_texts(path: Path) -> list[str]:
    """Read one text per line. Blank lines and lines starting with # are skipped."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as e:  # file missing, no permission, etc.
        raise AppError(f"Could not read {path}: {e}") from e

    texts = []
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#"):
            texts.append(line)

    return texts


class SemanticSearch:
    """Find the texts whose meaning is closest to a query."""

    def __init__(
        self, texts: Sequence[str], model: SentenceTransformer | None = None
    ) -> None:
        if not texts:
            raise AppError("There are no texts to search in.")
        self.texts = list(texts)
        # Both are created later, the first time they are needed.
        self._model = model
        self._embeddings = None

    @property
    def model(self) -> SentenceTransformer:
        """Load the model on first use, then reuse it."""
        if self._model is None:
            logger.info("Loading embedding model %s ...", cfg.model)
            self._model = SentenceTransformer(cfg.model)
        return self._model

    @property
    def embeddings(self):
        """Embed all the texts on first use, then reuse the results."""
        if self._embeddings is None:
            logger.info("Embedding %d texts ...", len(self.texts))
            self._embeddings = self.model.encode(self.texts)
        return self._embeddings

    def search(
        self, query: str, top_k: int = 3, min_score: float = -1.0
    ) -> list[SearchResult]:
        """Return up to top_k texts, best first, with score >= min_score."""
        if not query.strip():
            raise AppError("The query is empty.")

        try:
            query_embedding = self.model.encode(query)
            hits = util.semantic_search(query_embedding, self.embeddings, top_k=top_k)[
                0
            ]
        except Exception as e:
            raise AppError(f"Search failed: {e}") from e

        return [
            SearchResult(text=self.texts[hit["corpus_id"]], score=hit["score"])
            for hit in hits
            if hit["score"] >= min_score
        ]
