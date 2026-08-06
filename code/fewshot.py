"""Builds the few-shot example block for CLASSIFY_PROMPT from
dataset/sample_messages.csv.

Deterministic 20/10 split by file order (every 3rd row held out) so it's
reproducible: the 10 held-out rows are never shown to the model as examples,
keeping evaluation/main.py's accuracy check genuinely out-of-sample. The real
110-message submission run has no such concern (we're not scoring against
sample_messages.csv there), so it uses all 30 rows as the example bank.
"""

import csv
from pathlib import Path

HELDOUT_IDS = {
    "sample_msg_003",
    "sample_msg_006",
    "sample_msg_009",
    "sample_msg_012",
    "sample_msg_015",
    "sample_msg_041",
    "sample_msg_044",
    "sample_msg_047",
    "sample_msg_050",
    "sample_msg_053",
}

SNIPPET_CHARS = 150


def _load_sample_rows(dataset_dir: Path) -> list[dict]:
    path = dataset_dir / "sample_messages.csv"
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_fewshot_block(dataset_dir: Path, exclude_holdout: bool) -> str:
    rows = _load_sample_rows(dataset_dir)
    if exclude_holdout:
        rows = [r for r in rows if r["message_id"] not in HELDOUT_IDS]

    lines = []
    for r in rows:
        snippet = (r.get("message_text") or "").strip().replace("\n", " ")
        if not snippet:
            snippet = f"[{r.get('media_type') or 'text'} message, no text content]"
        elif len(snippet) > SNIPPET_CHARS:
            snippet = snippet[:SNIPPET_CHARS] + "…"
        lines.append(
            f'- "{snippet}" -> action={r["action"]}, message_type={r["message_type"]} '
            f"(reason: {r['reason']})"
        )
    return "\n".join(lines)
