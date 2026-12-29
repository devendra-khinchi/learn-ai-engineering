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

   This installs `torch` and `transformers`, which are large. The first
   `sentiment_analyzer` run also downloads a ~250 MB model from Hugging Face.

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

Type `q` to quit either program. Ctrl+C also exits cleanly.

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

## Daily limit

Each project has a daily token limit (in its `settings.py`). Usage is saved per
project in `data/usage.json`, so restarting a program does not reset it. The
count starts again on a new date.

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
└── sentiment_analyzer/
    ├── settings.py    Sentiment-only settings
    ├── core.py        LLM analyzer and NLI classifier
    └── main.py        The command-line interface
tests/                 Tests (fake client and classifier: no internet or API key needed)
data/                  Local data such as usage.json (ignored by Git)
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
