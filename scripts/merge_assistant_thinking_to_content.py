#!/usr/bin/env python3
# coding=utf-8
"""Merge assistant thinking field into assistant content for JSONL data."""

import argparse
import json
import sys
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge assistant 'thinking' into 'content' for each JSONL row."
    )
    parser.add_argument(
        "--input-file-path",
        type=str,
        required=True,
        help="Path to input JSONL file.",
    )
    parser.add_argument(
        "--output-file-path",
        type=str,
        required=True,
        help="Path to output JSONL file.",
    )
    parser.add_argument(
        "--thinking-key",
        type=str,
        default="thinking",
        help="Field name that stores assistant thinking content.",
    )
    parser.add_argument(
        "--drop-thinking-key",
        action="store_true",
        help="Drop the thinking key after merge (default: keep).",
    )
    return parser.parse_args()


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def merge_assistant_message(
    msg: Dict[str, Any],
    thinking_key: str,
    drop_thinking_key: bool,
) -> bool:
    if msg.get("role") != "assistant" or thinking_key not in msg:
        return False

    thinking_text = _to_text(msg.get(thinking_key)).strip()
    content_text = _to_text(msg.get("content")).strip()

    if thinking_text:
        if content_text:
            msg["content"] = f"<think>\n{thinking_text}\n</think>\n\n{content_text}"
        else:
            msg["content"] = f"<think>\n{thinking_text}\n</think>"

    if drop_thinking_key:
        msg.pop(thinking_key, None)

    return bool(thinking_text)


def main() -> None:
    args = parse_args()

    total_rows = 0
    total_messages = 0
    merged_messages = 0
    skipped_lines = 0

    with open(args.input_file_path, "r", encoding="utf-8") as fin, open(
        args.output_file_path, "w", encoding="utf-8"
    ) as fout:
        for line_no, raw_line in enumerate(fin, start=1):
            line = raw_line.strip()
            if not line:
                continue
            total_rows += 1

            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                skipped_lines += 1
                print(
                    f"[WARN] line {line_no}: invalid json, skipped ({e})",
                    file=sys.stderr,
                )
                continue

            conversations = row.get("conversations", [])
            if not isinstance(conversations, list):
                skipped_lines += 1
                print(
                    f"[WARN] line {line_no}: 'conversations' is not a list, skipped",
                    file=sys.stderr,
                )
                continue

            for msg in conversations:
                if not isinstance(msg, dict):
                    continue
                total_messages += 1
                if merge_assistant_message(
                    msg, args.thinking_key, args.drop_thinking_key
                ):
                    merged_messages += 1

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("Done.")
    print(f"Input rows processed: {total_rows}")
    print(f"Messages scanned: {total_messages}")
    print(f"Assistant messages merged: {merged_messages}")
    print(f"Lines skipped: {skipped_lines}")
    print(f"Output file: {args.output_file_path}")


if __name__ == "__main__":
    main()
