#!/usr/bin/env python3
"""Train and evaluate a SeniorCare intent classifier with causal-LM SFT and LoRA."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FIELDS = ("TEST_ID", "USER_INPUT", "TARGET_INTENT")


def load_data(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        rows = [{key: (row.get(key) or "").strip() for key in FIELDS} for row in reader]
    if not rows or any(not row[key] for row in rows for key in FIELDS):
        raise ValueError("CSV must contain rows with nonempty TEST_ID, USER_INPUT and TARGET_INTENT")
    if len({row['TEST_ID'] for row in rows}) != len(rows):
        raise ValueError("TEST_ID values must be unique")
    if len({row['USER_INPUT'].casefold() for row in rows}) != len(rows):
        raise ValueError("Duplicate user inputs found; review duplicates and conflicting labels")
    counts = Counter(row["TARGET_INTENT"] for row in rows)
    if len(counts) < 2 or min(counts.values()) < 5:
        raise ValueError("Provide at least two intent labels and five examples per label")
    return rows


def split_data(rows, seed=42):
    """Stratify each label into approximately 60/20/20, independently of input order."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["TARGET_INTENT"]].append(row)
    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    for label in sorted(grouped):
        group = sorted(grouped[label], key=lambda row: row["TEST_ID"])
        rng.shuffle(group)
        n_test = max(1, round(len(group) * .2))
        n_val = max(1, round(len(group) * .2))
        splits["test"].extend(group[:n_test])
        splits["validation"].extend(group[n_test:n_test + n_val])
        splits["train"].extend(group[n_test + n_val:])
    for group in splits.values():
        rng.shuffle(group)
    return splits


def encode_example(tokenizer, row, system, max_length):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": row["USER_INPUT"]}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": row["TARGET_INTENT"]}], tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError(f"{row['TEST_ID']}: incompatible chat template or empty completion")
    if len(full) > max_length:
        raise ValueError(f"{row['TEST_ID']}: {len(full)} tokens exceeds --max-length {max_length}")
    return {"input_ids": full, "attention_mask": [1] * len(full), "labels": [-100] * len(prefix) + full[len(prefix):]}


def classify(model, tokenizer, text, system, max_new_tokens):
    import torch
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    device = next(model.parameters()).device
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(device)
    model.eval()
    with torch.no_grad():
        generated = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(generated[0, ids.shape[-1]:], skip_special_tokens=True).strip()


def evaluate(model, tokenizer, rows, labels, system, max_new_tokens, output_path):
    results = []
    for number, row in enumerate(rows, 1):
        raw = classify(model, tokenizer, row["USER_INPUT"], system, max_new_tokens)
        results.append({**row, "RAW_OUTPUT": raw, "PREDICTED_INTENT": raw if raw in labels else "INVALID_OUTPUT"})
        if number % 25 == 0 or number == len(rows):
            print(f"Evaluation: {number}/{len(rows)}", flush=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[*FIELDS, "RAW_OUTPUT", "PREDICTED_INTENT"])
        writer.writeheader()
        writer.writerows(results)
    correct = sum(row["TARGET_INTENT"] == row["PREDICTED_INTENT"] for row in results)
    metrics = {"accuracy": correct / len(results), "correct": correct, "examples": len(results), "per_class": {}}
    for label in labels:
        tp = sum(r["TARGET_INTENT"] == label and r["PREDICTED_INTENT"] == label for r in results)
        fp = sum(r["TARGET_INTENT"] != label and r["PREDICTED_INTENT"] == label for r in results)
        fn = sum(r["TARGET_INTENT"] == label and r["PREDICTED_INTENT"] != label for r in results)
        metrics["per_class"][label] = {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0, "support": tp + fn}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/intent/golden_test.csv", help="Labeled CSV; used for training as well as validation/test")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local model path")
    parser.add_argument("--output-dir", help="New run directory; defaults to a timestamped directory under outputs")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline", action="store_true", help="Evaluate base model on test set before training")
    parser.add_argument("--validate-only", action="store_true", help="Check and split data without downloading a model")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.learning_rate <= 0 or args.max_length < 2 or args.max_new_tokens < 1:
        parser.error("Training settings must be positive")
    rows = load_data(args.data)
    splits = split_data(rows, args.seed)
    labels = sorted({row["TARGET_INTENT"] for row in rows})
    print("Dataset:", args.data, "| labels:", len(labels))
    print(" | ".join(f"{name}: {len(group)}" for name, group in splits.items()))
    print("WARNING: The source CSV is split for training; it is not wholly held out. Related or templated rows may leak across splits.")
    if args.validate_only:
        return
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f-UTC")
    output_dir = Path(args.output_dir) if args.output_dir else Path("outputs") / f"intent-sft-{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, group in splits.items():
        with (output_dir / f"{name}_split.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(group)
    system = "Classify the SeniorCare request. Return exactly one label and no explanation. Labels: " + ", ".join(labels) + "."
    (output_dir / "run_config.json").write_text(json.dumps({**vars(args), "labels": labels, "system_prompt": system}, indent=2) + "\n", encoding="utf-8")
    set_seed(args.seed)
    print("Loading model:", args.model, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_data = [encode_example(tokenizer, row, system, args.max_length) for row in splits["train"]]
    val_data = [encode_example(tokenizer, row, system, args.max_length) for row in splits["validation"]]
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.config.pad_token_id = tokenizer.pad_token_id
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    print("Device:", device, "| base parameters:", f"{sum(p.numel() for p in model.parameters()):,}", flush=True)
    print("Base inference sample:", classify(model, tokenizer, "I need a ride to my appointment.", system, args.max_new_tokens), flush=True)
    if args.baseline:
        baseline = evaluate(model, tokenizer, splits["test"], labels, system, args.max_new_tokens, output_dir / "base_test_predictions.csv")
        (output_dir / "base_test_metrics.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"Base test accuracy: {baseline['accuracy']:.1%}")
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
    model.print_trainable_parameters()

    def collate(features):
        length = max(len(f["input_ids"]) for f in features)
        padding = {"input_ids": tokenizer.pad_token_id, "attention_mask": 0, "labels": -100}
        return {key: torch.tensor([f[key] + [value] * (length - len(f[key])) for f in features], dtype=torch.long) for key, value in padding.items()}

    arguments = TrainingArguments(output_dir=str(output_dir), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1, gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate, seed=args.seed, logging_steps=10, eval_strategy="epoch", save_strategy="epoch", report_to="none", use_cpu=(device == "cpu"))
    trainer = Trainer(model=model, args=arguments, train_dataset=train_data, eval_dataset=val_data, data_collator=collate)
    trainer.train()
    validation_metrics = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / "validation_metrics.json").write_text(json.dumps(validation_metrics, indent=2) + "\n", encoding="utf-8")
    print("Adapter saved:", output_dir, flush=True)
    metrics = evaluate(trainer.model, tokenizer, splits["test"], labels, system, args.max_new_tokens, output_dir / "test_predictions.csv")
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Fine-tuned test accuracy: {metrics['accuracy']:.1%} ({metrics['correct']}/{metrics['examples']})")
    print("Outputs:", output_dir)


if __name__ == "__main__":
    main()
