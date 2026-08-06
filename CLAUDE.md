# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

The import above pulls in `AGENTS.md`, which is the actual source of truth for this repo (agreed-upon by every
AI-tool vendor it lists, not just Claude). It governs onboarding, mandatory per-turn conversation logging to a file
**outside** this repo, and the project contract. Read it in full before doing anything else — do not skip or
shortcut its logging/onboarding flow.

## Current repo state

This is a **starter repo** for the HackerRank Orchestrate hackathon (Message Notification Router). As of now:

- `code/main.py` and `code/evaluation/main.py` exist but are **empty stubs** — there is no implementation, no
  dependency manifest, no linter config, and no test suite yet. There is nothing to build/lint/test/run until a
  solution is written into them (or into whatever files/language you choose).
- The only required behavior is the I/O contract below — there is no required framework or language.

## The task

Read every row of `dataset/messages.csv` and write `dataset/output.csv` with **exactly one row per `message_id`**
and these columns, in order:

```
message_id,action,message_type,reason,confidence,evidence_message_ids
```

- `action` ∈ `notify | digest | mute`
- `message_type` ∈ `personal | urgent | event | payment | business_update | promotion | greeting | forward | spam | scam | unknown`
- `evidence_message_ids`: `;`-separated `message_id`s from `message_history.csv` used as evidence, or `none`

Full field-level spec, allowed values, and evaluation criteria are in `problem_statement.md`. `dataset/sample_messages.csv`
has the same schema as `messages.csv` plus filled-in output columns — use it only to learn the expected output
*style*, not as ground truth to special-case against (no hardcoded per-message labels).

Python is suggested (`code/main.py` as entry point) but any language is acceptable, as long as it's runnable from
the terminal, reads only from `dataset/`, and reads any secrets (e.g. LLM API keys) from environment variables.

## Data model (`dataset/`)

All files join on `message_id`, `user_id`, `group_id`, `business_id`, `sender_user_id`, and `image_id`/`voice_note_id`
(via `media_id`):

- **`messages.csv`** — the input to route. `message_text` is empty for voice notes.
- **`users.csv`** — per-user `do_not_disturb_window` (quiet hours) plus 30-day engagement counters (opened/replied/
  dismissed/reported).
- **`groups.csv`** + **`group_members.csv`** — group-level metadata (type, size, admins) and each user's per-group
  role/activity/mute state.
- **`business_accounts.csv`** + **`user_business_history.csv`** — business sender identity/verification/domain/report
  signals, and whether *this specific user* has a real relationship with that business (orders, opt-in/opt-out,
  reply history). The same business can be legitimate for one user and unwanted for another.
- **`message_history.csv`** + **`message_events.csv`** — past messages and how each user reacted to them (opened,
  replied, dismissed, muted, reported). This is the primary source for `evidence_message_ids` and for detecting
  repetition/ignored patterns.
- **`images.csv`** / **`voice_notes.csv`** — id → file path lookup into `dataset/media/{images,audio}`. These only
  provide paths; a real solution is expected to inspect the media itself (OCR/vision on images, ASR on voice notes),
  not just the filename or extension.
- **`daily_notification_summary.csv`** — per-user/day notification volume; useful for `digest` vs `notify` load
  balancing (e.g. avoid over-notifying a user who's already had a heavy day).
- **`output.csv`** — blank submission template to be filled in, one row per `message_id`.

## Constraints to preserve

- Never use organizer-only files (anything outside `dataset/`) for predictions, and never hardcode labels.
- Prefer deterministic behavior where possible.
- The routing decision is personalized: identical-looking messages can warrant different actions depending on the
  receiving user's history, quiet hours, relationship to the sender/business, and recent notification load — don't
  build logic that only looks at the message in isolation.
