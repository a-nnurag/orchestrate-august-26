# Message Notification Router — Solution

A LangGraph pipeline that routes every message in `dataset/messages.csv` to `notify`/`digest`/`mute`
with a `message_type`, `reason`, `confidence`, and `evidence_message_ids`, per `problem_statement.md`.

## Architecture

One `StateGraph` (`graph.py`), invoked once per message:

```
build_context → [describe_image | transcribe_voice | text passthrough] → find_evidence
              → compute_risk_flags → classify (LLM) → decide (deterministic overrides) → format_row
```

- **Deterministic layer** (`risk.py`, `evidence.py`, `context.py`) — no LLM: joins every reference
  CSV, retrieves same-user historical evidence (stopword-filtered Jaccard similarity), and computes
  risk flags (business impersonation, prompt-injection, bulk-sender spam pattern, quiet hours).
  Several of these flags force a hard override in `decide()` regardless of what the LLM concludes —
  the router doesn't rely on the LLM alone for the highest-stakes calls.
- **LLM layer** (`llm.py`) — three model calls, each with a fallback chain so a single vendor running
  out of quota can't take the whole run down:
  - `classify` — **local Ollama (`qwen2.5vl:7b`)** primary, falling back to Groq
    `llama-3.3-70b-versatile` then `llama-3.1-8b-instant` if Ollama is unavailable.
  - `describe_image` — local Ollama (`qwen2.5vl:7b`), combined with the message's own caption text.
  - `transcribe_voice` — Groq's hosted `whisper-large-v3`, with hallucination-segment filtering.
  - The prompt includes a message_type disambiguation rubric and ~20 few-shot examples drawn from
    `dataset/sample_messages.csv` (see `fewshot.py`).
- **Confidence** is not just the LLM's self-report — when a deterministic override fires, confidence
  comes from `risk.combine_confidence()`, a Wilson-lower-bound backtest of each flag against
  `message_history.csv`/`message_events.csv` outcomes, log-odds combined if multiple flags co-fire.

See `learning.md` (in this same directory) for the full write-up of every issue found during
development and how each was fixed — the summary below is just an index into it.

## Research & terminology used

Concepts pulled in from outside research during development, each grounding a specific decision
(not used decoratively) — see `learning.md` for the source citations and the full reasoning behind
each:

| Term | What it means | Where it's used |
|---|---|---|
| **Weight of Evidence (WoE) / Naive Bayes log-odds combination** | A fraud-detection technique for combining several independent weak signals into one calibrated probability by converting each to log-odds and summing, rather than picking whichever fired first or guessing a number | `risk.combine_confidence()` — confidence for deterministic overrides |
| **Wilson score lower bound** | A statistically conservative estimate of a true rate from a small sample (more honest than the raw rate or Laplace smoothing when n is only 15–31) | Same function — turns raw historical hit-rates per risk flag into defensible confidence values |
| **TRAI SMS classification (Transactional / Service / Promotional)** | India's real regulatory taxonomy for commercial messages — OTPs/payment confirmations are "transactional" (time-sensitive, delivered through DND); loan/financial marketing is legally "promotional", never transactional | Grounds the `payment` vs `promotion` vs `scam` disambiguation in `CLASSIFY_PROMPT` |
| **Chain-of-verification (CoVe) / self-consistency** | LLM techniques for catching errors by re-checking or re-sampling a model's own answer | Discussed and evaluated, **not implemented** — self-consistency was rejected because it measures agreement, not correctness, and this model's error was a systematic bias (would just agree with its own wrong answer repeatedly), not random noise |
| **Few-shot "first-example effect"** | Research finding that for classification/label-boundary tasks, the first few-shot example captures most of the achievable accuracy gain, with steep diminishing returns after | Motivated the 20-example few-shot block in `fewshot.py` — measured as the single biggest accuracy lever pulled this session |
| **Whisper hallucination (avg_logprob / compression_ratio / no_speech_prob)** | Whisper can produce fluent but fabricated text on silent/noisy audio instead of correctly outputting nothing; segment-level confidence metadata can flag (not perfectly) when this happened | `transcribe_voice`'s `verbose_json` segment filtering |

## Setup

1. **Python deps** (a venv is recommended, e.g. `code/.venv`):
   ```
   pip install -r requirements.txt
   ```
2. **Groq key** (free, no card — used for the classify fallback chain and voice transcription):
   `console.groq.com/keys` → copy `.env.example` to `.env` and set `GROQ_API_KEY`.
3. **Ollama** (free, local — used for image description and as the primary classifier):
   - Install: `ollama.com/download`
   - Pull the model this pipeline expects: `ollama pull qwen2.5vl:7b`
   - Make sure the Ollama server is running before you run `main.py` (the desktop app, or `ollama serve`).
   - Tested on an 8GB VRAM card (~7-8GB used); reduce `num_ctx` in `llm.py` if you're tighter on VRAM.

## Running

```
python main.py                                              # full run: writes dataset/output.csv
python main.py --limit 5                                    # quick smoke test, first 5 messages
python main.py --input <file> --output <file>                # run against any messages.csv-shaped file
python main.py --sleep 0                                    # skip the between-message pacing delay
```

`main.py` writes `output.csv` incrementally (one row at a time, flushed immediately), so it's
inspectable mid-run and a crash partway through never loses completed rows.

## Evaluating accuracy

```
python evaluation/main.py                # runs the router on dataset/sample_messages.csv,
                                          # scores only the 10 held-out rows (fewshot.HELDOUT_IDS)
python evaluation/main.py --all-samples  # also prints the all-30 score (contaminated reference —
                                          # 20 of those rows are shown to the model as examples)
```

The held-out score is the only genuinely out-of-sample accuracy check — the other 20 sample rows are
baked into the prompt as few-shot examples for the real run against `messages.csv`.
