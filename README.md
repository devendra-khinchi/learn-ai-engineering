# ai-engineering

Hands-on projects from an AI engineering course. Each project lives in its own
folder under `src/ai_engineering/` and shares the same config, usage tracking
and logging.

## Setup

1. Install [uv](https://docs.astral.sh/uv/) (Python 3.13+ is needed; uv can install it).
2. Copy `.env.example` to `.env` and fill in your keys.
3. Install everything:

   ```bash
   uv sync
   ```

### Environment variables

| Variable         | Needed by | Description                                     |
| ---------------- | --------- | ----------------------------------------------- |
| `GROQ_API_KEY`   | chatbot   | Groq API key                                    |
| `HF_TOKEN`       | later     | Hugging Face token (not used yet)               |
| `TAVILY_API_KEY` | later     | Web search key (not used yet)                   |
| `DATABASE_URL`   | later     | Postgres connection (not used yet)              |
| `LOG_LEVEL`      | all       | `DEBUG`, `INFO`, `WARNING` (default) or `ERROR` |

A key is only checked when a project actually needs it, so you only have to
set the ones for the project you run.

## Projects

| Project | Run with         | What it does                                                         |
| ------- | ---------------- | -------------------------------------------------------------------- |
| chatbot | `uv run chatbot` | Streaming CLI chatbot with summaries, token limits and a cost report |

### chatbot

- Streams answers as they are generated.
- Keeps the recent messages and compresses older ones into a running summary.
- Rejects prompts that are too long and stops at a daily token limit. Daily
  usage is saved in `data/usage.json`, so restarting does not reset it.
- Shows friendly errors (bad key, rate limit, no internet) instead of crashing.
- Prints a report on exit: tokens, estimated price, usage today.

Type `q` to quit. Ctrl+C also exits cleanly.

All chatbot options (model, limits, prices, prompts) are in
`src/ai_engineering/chatbot/settings.py`.

## Project layout

```
src/ai_engineering/
├── config.py          Shared: .env loading, API keys, paths
├── usage.py           Shared: daily token usage saved per project
├── logging_setup.py   Shared: logging configuration
└── chatbot/
    ├── settings.py    Chatbot-only settings (model, limits, prices, prompts)
    ├── core.py        The "brain": no print or input, easy to test
    └── main.py        The command-line interface
tests/                 Tests (use a fake client, no internet or API key needed)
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

## Adding a new project

1. Create `src/ai_engineering/<name>/` with an `__init__.py`.
2. Put its own options in `<name>/settings.py` and use `settings.require("...")`
   from `config.py` for any API keys.
3. Keep the logic separate from the printing, like `core.py` and `main.py`.
4. Call `setup_logging()` at startup and `usage.py` if the project calls a paid API.
5. Add a command under `[project.scripts]` in `pyproject.toml`, a row in the
   Projects table above, and tests in `tests/`.
