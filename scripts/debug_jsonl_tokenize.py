#!/usr/bin/env python3
# coding=utf-8

import argparse
import json
from typing import Any, Dict, Iterable, List, Optional

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Debug tokenizer input_ids from JSONL conversations."
    )
    parser.add_argument("--jsonl-path", type=str, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--start-line", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--merge-thinking", action="store_true")
    parser.add_argument("--print-rendered-text", action="store_true")
    parser.add_argument("--print-decoded", action="store_true")
    return parser.parse_args()


def safe_lines(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] line {line_no}: invalid JSON, skipped ({e})")


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    chunks.append(str(item.get("text", "")))
                elif "text" in item:
                    chunks.append(str(item.get("text", "")))
                elif "content" in item:
                    chunks.append(str(item.get("content", "")))
            else:
                chunks.append(str(item))
        return "".join(chunks)
    return str(content)


def normalize_messages(
    raw_conversations: Any, merge_thinking: bool = False
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    if not isinstance(raw_conversations, list):
        return messages

    for msg in raw_conversations:
        if not isinstance(msg, dict):
            continue

        role = msg.get("role", msg.get("from"))
        if role is None:
            continue
        role = str(role).strip().lower()
        if role not in {"system", "user", "assistant", "tool"}:
            continue

        content = _stringify_content(msg.get("content", msg.get("value", "")))
        if merge_thinking and role == "assistant":
            thinking = _stringify_content(msg.get("thinking", ""))
            if thinking:
                content = f"<think>{thinking}</think>{content}"

        messages.append({"role": role, "content": content})
    return messages


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=args.trust_remote_code
    )

    selected = 0
    for line_no, row in safe_lines(args.jsonl_path):
        if line_no <= args.start_line:
            continue
        if selected >= args.num_samples:
            break

        conversations = row.get("conversations", [])
        messages = normalize_messages(conversations, merge_thinking=args.merge_thinking)
        if not messages:
            print(f"[WARN] line {line_no}: no valid messages, skipped")
            continue

        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        encoded = tokenizer(
            rendered,
            add_special_tokens=False,
            truncation=True,
            max_length=args.max_length,
            return_tensors=None,
        )
        input_ids: List[int] = encoded["input_ids"]

        print("=" * 80)
        print(f"line_no: {line_no}")
        print(f"id: {row.get('id')}")
        print(f"messages: {len(messages)}")
        print(f"input_ids_len: {len(input_ids)} (max_length={args.max_length})")
        print("input_ids:")
        print(input_ids)

        if args.print_rendered_text:
            print("rendered_text_repr:")
            print(repr(rendered))

        if args.print_decoded:
            print("decoded_from_input_ids:")
            print(tokenizer.decode(input_ids, skip_special_tokens=False))

        selected += 1

    if selected == 0:
        print("[INFO] No sample printed. Check --start-line/--num-samples/jsonl content.")


if __name__ == "__main__":
    main()
