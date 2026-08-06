"""Scores router predictions against dataset/sample_messages.csv's solved labels.

Scores only the 10 held-out rows (fewshot.HELDOUT_IDS) by default, since the
other 20 are now used as few-shot examples in the prompt itself (see
../fewshot.py) — scoring those would measure memorization of the prompt, not
generalization. Pass --all-samples to score all 30 anyway, clearly labeled as
a contaminated reference number, not a real accuracy measurement.

Usage:
    python main.py                                    # runs the router on the 30 samples, then scores the 10 held-out
    python main.py --predictions path/to/preds.csv     # scores an existing predictions file instead
    python main.py --all-samples                       # also prints the contaminated all-30 score, for reference
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
DATASET_DIR = CODE_DIR.parent / "dataset"

sys.path.insert(0, str(CODE_DIR))
from fewshot import HELDOUT_IDS  # noqa: E402


def _load(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {row["message_id"]: row for row in csv.DictReader(f)}


def score(truth_path: Path, predictions_path: Path, ids: set[str] | None, label: str) -> None:
    truth = _load(truth_path)
    pred = _load(predictions_path)
    if ids is not None:
        truth = {mid: t for mid, t in truth.items() if mid in ids}

    missing = set(truth) - set(pred)
    if missing:
        print(f"WARNING: {len(missing)} sample message_ids have no prediction: {sorted(missing)[:10]}")

    n = 0
    action_correct = type_correct = both_correct = 0
    conf_diffs = []
    mismatches = []

    for mid, t in truth.items():
        p = pred.get(mid)
        if p is None:
            continue
        n += 1
        a_ok = t["action"] == p["action"]
        ty_ok = t["message_type"] == p["message_type"]
        action_correct += a_ok
        type_correct += ty_ok
        both_correct += a_ok and ty_ok
        conf_diffs.append(abs(float(t["confidence"]) - float(p["confidence"])))
        if not (a_ok and ty_ok):
            mismatches.append((mid, t["action"], p["action"], t["message_type"], p["message_type"]))

    print(f"\n=== {label} (n={n}) ===")
    print(f"action accuracy:       {action_correct}/{n} = {action_correct / n:.1%}")
    print(f"message_type accuracy: {type_correct}/{n} = {type_correct / n:.1%}")
    print(f"both correct:          {both_correct}/{n} = {both_correct / n:.1%}")
    print(f"mean |confidence diff|: {sum(conf_diffs) / n:.3f}")

    if mismatches:
        print("mismatches (id, truth_action, pred_action, truth_type, pred_type):")
        for m in mismatches:
            print(" ", m)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="path to an existing predictions CSV; if omitted, runs the router on sample_messages.csv first",
    )
    parser.add_argument(
        "--all-samples",
        action="store_true",
        help="also score all 30 rows (contaminated reference number — 20 of them were shown as few-shot examples)",
    )
    args = parser.parse_args()

    truth_path = args.dataset_dir / "sample_messages.csv"
    predictions_path = args.predictions

    if predictions_path is None:
        predictions_path = EVAL_DIR / "_sample_predictions.csv"
        print(f"Running the router on {truth_path} (--fewshot-holdout) ...")
        subprocess.run(
            [
                sys.executable,
                str(CODE_DIR / "main.py"),
                "--input",
                str(truth_path),
                "--output",
                str(predictions_path),
                "--fewshot-holdout",
            ],
            check=True,
        )
        print()

    score(truth_path, predictions_path, HELDOUT_IDS, "held-out (n=10, genuinely out-of-sample)")
    if args.all_samples:
        score(truth_path, predictions_path, None, "all 30 (CONTAMINATED — 20 shown as few-shot examples)")


if __name__ == "__main__":
    main()
