"""Deterministic evidence retrieval — no embeddings/LLM needed at this corpus size.

Scores this message's text against the user's own message_history.csv rows with
plain token-overlap (Jaccard on lowercased word sets), which is enough to surface
same-sender repeats and near-duplicate templates in a 412-row history.

Stopwords are filtered before scoring so similarity reflects shared content
words, not shared function words ("the", "your", "please") that inflate
overlap between otherwise-unrelated messages. Filtering stopwords raises raw
Jaccard scores across the board (smaller denominator), so MIN_SCORE was bumped
from 0.35 (unfiltered) to 0.45 to compensate — re-validate with the held-out
eval if this is ever retuned.
"""

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Minimal English stopword list — common function words only, not a full NLTK-
# style list, since over-stripping risks removing genuinely distinguishing
# words in short WhatsApp-style messages.
_STOPWORDS = frozenset(
    """
    a an the this that these those is are was were be been being
    to of in on at for with from by as it its your you our their his her
    and or but if then so not no do does did have has had will would can
    could should may might i we they he she them him us my mine yours
    please pls kindly here there just now today
    """.split()
)

MIN_SCORE = 0.45
TOP_K = 3


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def find_evidence(resolved_text: str, message: dict, candidates: list[dict]) -> dict:
    query_tokens = _tokens(resolved_text)
    scored = []
    for cand in candidates:
        hist = cand["history"]
        score = _jaccard(query_tokens, _tokens(hist.get("message_text", "")))
        same_sender = bool(message.get("sender_user_id")) and hist.get(
            "sender_user_id"
        ) == message.get("sender_user_id")
        same_business = bool(message.get("business_id")) and hist.get(
            "business_id"
        ) == message.get("business_id")
        if score >= MIN_SCORE or same_sender or same_business:
            scored.append(
                {
                    "message_id": hist["message_id"],
                    "score": round(score, 3),
                    "same_sender": same_sender,
                    "same_business": same_business,
                    "event": cand["event"],
                    "history": hist,
                }
            )

    scored.sort(key=lambda c: c["score"], reverse=True)
    top = scored[:TOP_K]
    # evidence_ids mirrors exactly what's shown to the LLM as candidates, so the
    # classify node never cites a message_id in `reason` that isn't also listed
    # in evidence_message_ids.
    evidence_ids = [c["message_id"] for c in top]
    return {
        "evidence_ids": evidence_ids,
        "evidence_candidates": top,
    }
