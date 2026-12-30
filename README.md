# ai-engineering

Hands-on projects from an AI engineering course. Each project lives in its own
folder under `src/ai_engineering/` and shares the same config, error classes,
usage tracking and logging.

## Setup

1. Install [uv](https://docs.astral.sh/uv/) (Python 3.13+ is needed; uv can install it).
2. Copy `.env.example` to `.env` and add your `GROQ_API_KEY`.
3. Install everything:

   ```bash
   uv sync
   ```

   This installs `torch`, `transformers` and `sentence-transformers`, which are
   large. The first run of `sentiment_analyzer` or `embedding` also downloads a
   model from Hugging Face (about 250 MB and 90 MB).

### Environment variables

| Variable         | Needed by | Description                                     |
| ---------------- | --------- | ----------------------------------------------- |
| `GROQ_API_KEY`   | chatbot, sentiment_analyzer | Groq API key (required)       |
| `HF_TOKEN`       | optional  | Only for private or gated Hugging Face models   |
| `TAVILY_API_KEY` | later     | Web search key (not used yet)                   |
| `DATABASE_URL`   | later     | Postgres connection (not used yet)              |
| `LOG_LEVEL`      | all       | `DEBUG`, `INFO`, `WARNING` (default) or `ERROR` |

A key is only checked when a project actually needs it, so you only have to
set the ones for the project you run.

## Projects

| Project            | Run with                   | What it does                                                          |
| ------------------ | -------------------------- | --------------------------------------------------------------------- |
| chatbot            | `uv run chatbot`           | Streaming CLI chatbot with summaries, token limits and a cost report  |
| sentiment_analyzer | `uv run sentiment_analyzer`| Classifies text as Positive, Negative or Neutral with an LLM and with a local NLI model, side by side |
| embedding          | `uv run embedding`         | Semantic search: finds the sentences in `data/sentences.txt` closest in meaning to what you type |

Type `q` to quit any program. Ctrl+C also exits cleanly.

### chatbot

- Streams answers as they are generated.
- Keeps the recent messages and compresses older ones into a running summary.
- Rejects prompts that are too long and stops at a daily token limit.
- Shows friendly errors (bad key, rate limit, no internet) instead of crashing.
- Prints a report on exit: tokens, estimated price, usage today.

Options (model, limits, prices, prompts): `src/ai_engineering/chatbot/settings.py`.

### sentiment_analyzer

Runs every text through two methods and prints both results:

```
LLM  : Negative
NLI  : Positive (0.99)
```

- **LLM** (Groq): few-shot prompting. The answer is cleaned up and checked
  against the allowed labels.
- **NLI** (`typeform/distilbert-base-uncased-mnli`): a local zero-shot
  classifier that also returns a score. It is free and works offline once
  downloaded, but it reads words, not tone (it often misses sarcasm). Its score
  only compares the three labels with each other, so it is not a real
  confidence. It loads the first time it is used, not at startup.
- If one method fails, the other still prints its result.

Options (models, labels, few-shot examples, limits): `src/ai_engineering/sentiment_analyzer/settings.py`.

### embedding

Semantic search: type a query and get the texts closest **in meaning**, even
when they share no words with it.

```
Search for something (q to quit)...
will it rain?
0.5998  The weather forecast says heavy rain tomorrow
```

- The texts come from `data/sentences.txt`, one per line (blank lines and lines
  starting with `#` are ignored). Edit that file to search your own texts.
- Model: `sentence-transformers/all-MiniLM-L6-v2`. It runs locally, so there is
  no API key and no token cost. It loads on the first search, and the texts are
  embedded once and reused.
- The score is cosine similarity (1 = same meaning, about 0 = unrelated). Search
  always returns the closest texts, so matches below `min_score` are dropped.
  Tune `min_score` and `top_k` in `src/ai_engineering/embedding/settings.py`
  by looking at your own data (good matches scored about 0.33 to 0.60 here,
  unrelated text under 0.25).

## Daily limit

The projects that call the Groq API (chatbot, sentiment_analyzer) each have a
daily token limit in their `settings.py`. Usage is saved per project in
`data/usage.json`, so restarting a program does not reset it. The count starts
again on a new date. The embedding project runs locally and has no limit.

## Project layout

```
src/ai_engineering/
├── config.py          Shared: .env loading, API keys, paths
├── errors.py          Shared: AppError, PromptTooLongError, DailyLimitError
├── llm.py             Shared: Groq client, prompt length check, API error messages
├── usage.py           Shared: UsageTracker and the daily usage file
├── logging_setup.py   Shared: logging configuration
├── chatbot/
│   ├── settings.py    Chatbot-only settings
│   ├── core.py        The "brain": no print or input, easy to test
│   └── main.py        The command-line interface
├── sentiment_analyzer/
│   ├── settings.py    Sentiment-only settings
│   ├── core.py        LLM analyzer and NLI classifier
│   └── main.py        The command-line interface
└── embedding/
    ├── settings.py    Embedding-only settings (model, top_k, min_score, texts file)
    ├── core.py        SemanticSearch and load_texts
    └── main.py        The command-line interface
tests/                 Tests (fake clients and models: no internet or API key needed)
data/                  sentences.txt (tracked) and usage.json (ignored by Git)
```

The rule: shared code goes in `src/ai_engineering/`, everything else goes in
the project's own folder.

## Development

```bash
uv run pytest -v               # run the tests
uv run ruff check --fix .      # find and fix problems, sort imports
uv run ruff format .           # format the code
```

Set `LOG_LEVEL=INFO` in `.env` to see what the programs are doing (for example
when the chatbot summarizes old messages or the NLI model loads).

## Adding a new project

1. Create `src/ai_engineering/<name>/` with an `__init__.py`.
2. Put its own options in `<name>/settings.py`.
3. Keep the logic in `core.py` and the printing and `input()` in `main.py`.
4. Reuse the shared helpers: `make_groq_client` and `check_prompt_length` from
   `llm.py`, `UsageTracker` from `usage.py`, `AppError` from `errors.py`, and
   `setup_logging()` at startup. Use `settings.require("...")` from `config.py`
   for any other API key.
5. Add a command under `[project.scripts]` in `pyproject.toml`, a row in the
   Projects table above, and tests in `tests/`.
