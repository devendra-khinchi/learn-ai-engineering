from ai_engineering.embedding.core import SemanticSearch, load_texts
from ai_engineering.embedding.settings import embedding_settings as cfg
from ai_engineering.errors import AppError
from ai_engineering.logging_setup import setup_logging


def run_cli(search: SemanticSearch) -> None:
    while True:
        query = input("Search for something (q to quit)...\n").strip()

        if query.lower() == "q":
            print("Good luck.")
            break
        if not query:
            continue

        try:
            results = search.search(query, top_k=cfg.top_k, min_score=cfg.min_score)
        except AppError as e:
            print(f"[error] {e}")
            continue

        if not results:
            print("No good match found.")
            continue

        for result in results:
            print(f"{result.score:.4f} {result.text}")


def main():
    setup_logging()

    try:
        texts = load_texts(cfg.texts_file)
        search = SemanticSearch(texts)
    except AppError as e:
        raise SystemExit(f"Error: {e}") from e

    print(f"Loaded {len(texts)} texts from {cfg.texts_file.name}.")
    try:
        run_cli(search)
    except (KeyboardInterrupt, EOFError):  # Ctrl+C or Ctrl+D
        print("\nBye.")


if __name__ == "__main__":
    main()
