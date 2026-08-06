"""Entry point: routes every message in dataset/messages.csv and writes
dataset/output.csv in the required schema.

Usage:
    python main.py                  # full run
    python main.py --limit 5        # quick smoke test on the first 5 messages
    python main.py --input dataset/sample_messages.csv --output /tmp/sample_out.csv
"""

import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "dataset"

sys.path.insert(0, str(CODE_DIR))

# LLM output can contain arbitrary Unicode (smart quotes, non-breaking hyphens,
# currency symbols, ...) which crashes plain print() on Windows' default
# console codepage. Reconfigure so a console-encoding issue never takes down
# an otherwise-successful batch run.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

OUTPUT_COLUMNS = ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    p.add_argument("--input", type=Path, default=None, help="defaults to <dataset-dir>/messages.csv")
    p.add_argument("--output", type=Path, default=None, help="defaults to <dataset-dir>/output.csv")
    p.add_argument("--limit", type=int, default=None, help="only process the first N messages")
    p.add_argument("--sleep", type=float, default=1.5, help="seconds to sleep between messages (rate-limit safety)")
    p.add_argument(
        "--fewshot-holdout",
        action="store_true",
        help="exclude the 10 held-out sample_messages.csv rows from the few-shot "
        "prompt block, for honest accuracy scoring (used by evaluation/main.py). "
        "The real submission run should NOT set this — use all 30 as examples.",
    )
    return p.parse_args()


def main():
    load_dotenv(CODE_DIR / ".env")
    args = parse_args()

    import context
    import graph as graph_module

    dataset_dir = args.dataset_dir
    input_path = args.input or (dataset_dir / "messages.csv")
    output_path = args.output or (dataset_dir / "output.csv")

    print(f"Loading reference data from {dataset_dir} ...")
    data = context.load_all(dataset_dir)

    with open(input_path, newline="", encoding="utf-8-sig") as f:
        messages = list(csv.DictReader(f))

    if args.limit:
        messages = messages[: args.limit]

    print(f"Building LangGraph pipeline ...")
    app = graph_module.build_graph(data, holdout_fewshot=args.fewshot_holdout)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(messages)
    n_written = 0
    n_failed = 0

    # Open once and write/flush per message, so the file is inspectable mid-run
    # (`tail -f dataset/output.csv`) and a crash partway through still leaves
    # every completed row on disk instead of losing the whole batch.
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        f.flush()

        for i, message in enumerate(messages, start=1):
            print(
                f"[{i}/{total}] {message['message_id']} "
                f"({message['conversation_type']}, media={message.get('media_type') or 'text'}) ...",
                end=" ",
                flush=True,
            )
            try:
                result = app.invoke({"message": message})
                row = result["row"]
            except Exception as exc:  # noqa: BLE001 - keep the run going, one bad row shouldn't kill the batch
                n_failed += 1
                print(f"FAILED: {exc!r}")
                traceback.print_exc()
                row = {
                    "message_id": message["message_id"],
                    "action": "digest",
                    "message_type": "unknown",
                    "reason": f"router error, defaulted to digest: {exc}",
                    "confidence": 0.0,
                    "evidence_message_ids": "none",
                }
            else:
                print(f"-> {row['action']} / {row['message_type']} (conf={row['confidence']})")

            writer.writerow(row)
            f.flush()
            n_written += 1

            if i < total and args.sleep:
                time.sleep(args.sleep)

    print(f"\nWrote {n_written} rows ({n_failed} failed/defaulted) to {output_path}")


if __name__ == "__main__":
    main()
