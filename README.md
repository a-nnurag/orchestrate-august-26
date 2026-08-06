# HackerRank Orchestrate — Message Notification Router

A personalized WhatsApp message router built for the **HackerRank Orchestrate** 24-hour hackathon. For every
incoming message — text, image poster/screenshot, or voice note — it decides whether the receiving user should
be interrupted now (`notify`), see it later in a digest (`digest`), or never see it (`mute`), and it does this
per-user, not per-message: the same content can be `notify` for one recipient and `mute` for another depending on
their history with the sender, group, or business.

Full challenge spec (input/output schema, allowed values, evaluation criteria) is in
[`problem_statement.md`](./problem_statement.md).

## What's implemented

A LangGraph pipeline (`code/`) that combines a deterministic risk/evidence layer with a multi-vendor LLM layer:

- **Deterministic checks** (no LLM) — same-sender/same-business historical evidence retrieval, business
  impersonation detection, prompt-injection detection (the dataset contains real injection-wrapped scam payloads),
  bulk-sender spam patterns, and quiet-hours enforcement. Several of these force a hard override on the final
  decision regardless of what the LLM concludes.
- **LLM layer** — local Ollama (`qwen2.5vl:7b`) as the primary text classifier and image describer, with a Groq
  (`llama-3.3-70b` → `llama-3.1-8b`) fallback chain for classification and Groq Whisper for voice transcription
  (with hallucination-segment filtering).
- **Confidence** is computed, not self-reported: a Wilson-lower-bound backtest of each risk flag against real
  historical outcomes in `message_history.csv` / `message_events.csv`, log-odds combined when multiple flags
  co-fire.

See [`code/README.md`](./code/README.md) for the full architecture, setup, run, and evaluation instructions, and
[`learning.md`](./learning.md) for the write-up of every real issue hit during development (Whisper hallucination,
prompt injection found live in the message queue, taxonomy confusion, quota exhaustion, etc.) and how each was
fixed, with sources.

## Repository Layout

```text
.
├── AGENTS.md                         # Rules for AI coding tools + transcript logging
├── CLAUDE.md                         # Points Claude Code at AGENTS.md
├── problem_statement.md              # Full challenge statement
├── learning.md                       # Development log: issues hit and how they were fixed
├── README.md                         # You are here
├── code/                             # The solution
│   ├── main.py                       # Entry point — routes messages.csv, writes output.csv
│   ├── graph.py                      # LangGraph pipeline definition + classify prompt
│   ├── llm.py                        # Ollama/Groq model calls (classify, describe_image, transcribe_voice)
│   ├── risk.py                       # Deterministic risk flags + confidence backtesting
│   ├── evidence.py                   # Historical evidence retrieval (Jaccard similarity)
│   ├── context.py                    # Loads and joins all dataset/*.csv reference files
│   ├── fewshot.py                    # Few-shot example bank drawn from sample_messages.csv
│   ├── state.py                      # LangGraph state schema
│   ├── evaluation/main.py            # Scores predictions against sample_messages.csv
│   ├── requirements.txt
│   ├── .env.example                  # Copy to .env; never commit the real .env
│   └── README.md                     # Full architecture, setup, and run instructions
├── code_submission/                  # Packaged copy of code/ for zip submission
├── code_submission.zip                # Final code zip handed to HackerRank
└── dataset/
    ├── messages.csv                  # Messages to route
    ├── output.csv                    # Final predictions (one row per message_id)
    ├── sample_messages.csv           # Solved examples (few-shot bank + held-out eval set)
    ├── users.csv                     # User notification behavior
    ├── groups.csv                    # Group metadata
    ├── group_members.csv             # User-group relationships
    ├── business_accounts.csv         # Business sender metadata
    ├── user_business_history.csv     # User-business history
    ├── message_history.csv           # Historical messages
    ├── message_events.csv            # User reactions to historical messages
    ├── images.csv                    # Image IDs and media file paths
    ├── voice_notes.csv               # Voice note IDs and media file paths
    ├── daily_notification_summary.csv
    └── media/
        ├── images/
        └── audio/
```

## Quickstart

```
cd code
pip install -r requirements.txt
cp .env.example .env          # set GROQ_API_KEY
ollama pull qwen2.5vl:7b      # local vision + primary classifier model
python main.py                # writes dataset/output.csv
```

Full setup (Groq key, Ollama install/VRAM notes) and evaluation commands are in
[`code/README.md`](./code/README.md).

## Required output

Every row in `dataset/messages.csv` gets one row in `dataset/output.csv`:

| Column | Meaning |
|---|---|
| `message_id` | Incoming message ID |
| `action` | One of `notify`, `digest`, or `mute` |
| `message_type` | Best-fit message category |
| `reason` | Short human-readable explanation |
| `confidence` | Number from `0` to `1` |
| `evidence_message_ids` | Historical message IDs used as evidence; `none` if there is no useful evidence |

## Constraints preserved

- Never uses organizer-only files (anything outside `dataset/`) or hardcoded per-message labels.
- Deterministic where possible; the LLM is checked and overridden by risk logic on the highest-stakes calls.
- Secrets are read from environment variables (`code/.env`), never hardcoded.

## Chat Transcript Logging

This repo includes an [`AGENTS.md`](./AGENTS.md) file for AI coding tools. It asks compatible tools to append
conversation summaries to:

| Platform | Path |
|---|---|
| macOS / Linux | `$HOME/hackerrank_orchestrate_august26/log.txt` |
| Windows | `%USERPROFILE%\hackerrank_orchestrate_august26\log.txt` |

Upload this log as your chat transcript at submission time. Do not paste secrets into the chat.

## Submission

1. **Code zip**: [`code_submission.zip`](./code_submission.zip) — runnable solution, prompts/configs, README, and
   evaluation files.
2. **Predictions CSV**: [`dataset/output.csv`](./dataset/output.csv) — final predictions for all rows in
   `dataset/messages.csv`.
3. **Chat transcript**: the `log.txt` described above.

Before submitting, confirm:

- `dataset/output.csv` has one row per row in `dataset/messages.csv`.
- `dataset/output.csv` has the exact required columns in the exact required order.
- `code_submission.zip` is up to date with the latest `code/` contents.
