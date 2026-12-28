import logging

from ai_engineering.config import settings


def setup_logging() -> None:
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(levelname)s | %(name)s | %(message)s",
    )
