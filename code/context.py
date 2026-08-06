"""Loads every dataset/*.csv once and joins per-message context for the graph."""

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


def _load(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@dataclass
class Data:
    dataset_dir: Path
    users: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    group_members: dict = field(default_factory=dict)  # (group_id, user_id) -> row
    group_members_by_group: dict = field(default_factory=lambda: defaultdict(list))
    businesses: dict = field(default_factory=dict)
    user_business: dict = field(default_factory=dict)  # (user_id, business_id) -> row
    daily_summary: dict = field(default_factory=dict)  # (user_id, date) -> row
    history_by_id: dict = field(default_factory=dict)
    events_by_message_id: dict = field(default_factory=dict)
    history_by_user: dict = field(default_factory=lambda: defaultdict(list))
    images: dict = field(default_factory=dict)  # image_id -> file_path
    voice_notes: dict = field(default_factory=dict)  # voice_note_id -> file_path


def load_all(dataset_dir: Path) -> Data:
    data = Data(dataset_dir=dataset_dir)

    for row in _load(dataset_dir / "users.csv"):
        data.users[row["user_id"]] = row

    for row in _load(dataset_dir / "groups.csv"):
        data.groups[row["group_id"]] = row

    for row in _load(dataset_dir / "group_members.csv"):
        data.group_members[(row["group_id"], row["user_id"])] = row
        data.group_members_by_group[row["group_id"]].append(row)

    for row in _load(dataset_dir / "business_accounts.csv"):
        data.businesses[row["business_id"]] = row

    for row in _load(dataset_dir / "user_business_history.csv"):
        data.user_business[(row["user_id"], row["business_id"])] = row

    for row in _load(dataset_dir / "daily_notification_summary.csv"):
        data.daily_summary[(row["user_id"], row["date"])] = row

    events = _load(dataset_dir / "message_events.csv")
    for row in events:
        data.events_by_message_id[row["message_id"]] = row

    for row in _load(dataset_dir / "message_history.csv"):
        data.history_by_id[row["message_id"]] = row
        data.history_by_user[row["user_id"]].append(row)

    for row in _load(dataset_dir / "images.csv"):
        data.images[row["image_id"]] = row["file_path"]

    for row in _load(dataset_dir / "voice_notes.csv"):
        data.voice_notes[row["voice_note_id"]] = row["file_path"]

    return data


def group_mute_rate(data: Data, group_id: str) -> float | None:
    members = data.group_members_by_group.get(group_id or "", [])
    if not members:
        return None
    muted = sum(1 for m in members if m.get("group_muted_by_user") == "1")
    return round(muted / len(members), 2)


def build_context(message: dict, data: Data) -> dict:
    """Deterministic join across every reference CSV for one incoming message."""
    user_id = message["user_id"]
    group_id = message.get("group_id") or None
    business_id = message.get("business_id") or None
    sender_user_id = message.get("sender_user_id") or None
    date = message["created_at"].split(" ")[0]

    user = data.users.get(user_id)
    group = data.groups.get(group_id) if group_id else None
    group_member = data.group_members.get((group_id, user_id)) if group_id else None
    business = data.businesses.get(business_id) if business_id else None
    user_business = data.user_business.get((user_id, business_id)) if business_id else None
    daily = data.daily_summary.get((user_id, date))

    # Candidate evidence pool: this user's own history, plus anything from the
    # same sender/business, restricted to this user (message_history.csv rows
    # are already per-user, so filtering by user_id covers both).
    candidates = []
    for hist_row in data.history_by_user.get(user_id, []):
        event = data.events_by_message_id.get(hist_row["message_id"], {})
        candidates.append({"history": hist_row, "event": event})

    return {
        "user": user,
        "group": group,
        "group_member": group_member,
        "group_mute_rate": group_mute_rate(data, group_id) if group_id else None,
        "business": business,
        "user_business": user_business,
        "daily_summary": daily,
        "history_candidates": candidates,
    }
