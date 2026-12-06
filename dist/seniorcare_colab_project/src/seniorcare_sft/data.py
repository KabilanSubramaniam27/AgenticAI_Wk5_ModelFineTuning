"""Validate JSONL examples and encode assistant-only training targets."""
import json
from pathlib import Path

SYSTEM = "You are a SeniorCare assistant. Be helpful, avoid inventing records, and do not claim actions were completed without confirmation."


def read_examples(path):
    examples = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("prompt", "response")):
            raise ValueError(f"{path}:{number}: prompt and response must be non-empty strings")
        examples.append(row)
    if not examples:
        raise ValueError(f"{path}: no examples")
    return examples


def validate_splits(train, validation):
    train_prompts = {row["prompt"].strip().casefold() for row in train}
    duplicates = train_prompts & {row["prompt"].strip().casefold() for row in validation}
    if duplicates:
        raise ValueError("Training and validation contain identical prompts")


def encode_example(tokenizer, example, max_length, system_prompt=SYSTEM):
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": example["prompt"]}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": example["response"]}], tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix:
        raise ValueError("Chat template does not preserve the generation prompt prefix")
    if len(full) > max_length:
        raise ValueError(f"Example requires {len(full)} tokens, exceeding max_length={max_length}; shorten it or increase max_length")
    if len(full) <= len(prefix):
        raise ValueError("Example has no assistant target tokens")
    return {"input_ids": full, "attention_mask": [1] * len(full), "labels": [-100] * len(prefix) + full[len(prefix):]}
