"""Command line entry points for data validation, training, and generation."""
import argparse
import json
from pathlib import Path

from .data import SYSTEM, encode_example, read_examples, validate_splits


def load_config(path):
    import yaml
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def splits(cfg):
    train, validation = read_examples(cfg["train_file"]), read_examples(cfg["eval_file"])
    validate_splits(train, validation)
    return train, validation


def train(cfg):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    train_rows, eval_rows = splits(cfg)
    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_data = [encode_example(tokenizer, row, cfg["max_length"], cfg.get("system_prompt", SYSTEM)) for row in train_rows]
    eval_data = [encode_example(tokenizer, row, cfg["max_length"], cfg.get("system_prompt", SYSTEM)) for row in eval_rows]
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"])
    model.config.pad_token_id = tokenizer.pad_token_id
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_target_modules"]))
    model.print_trainable_parameters()

    def collate(features):
        length = max(len(f["input_ids"]) for f in features)
        return {key: torch.tensor([f[key] + [(-100 if key == "labels" else tokenizer.pad_token_id if key == "input_ids" else 0)] * (length - len(f[key])) for f in features], dtype=torch.long) for key in ("input_ids", "attention_mask", "labels")}

    args = TrainingArguments(output_dir=cfg["output_dir"], learning_rate=cfg["learning_rate"], num_train_epochs=cfg["num_train_epochs"], per_device_train_batch_size=cfg["per_device_train_batch_size"], per_device_eval_batch_size=1, gradient_accumulation_steps=cfg["gradient_accumulation_steps"], seed=cfg["seed"], logging_steps=1, save_strategy="epoch", eval_strategy="epoch", report_to="none", use_cpu=not (torch.cuda.is_available() or torch.backends.mps.is_available()))
    trainer = Trainer(model=model, args=args, train_dataset=train_data, eval_dataset=eval_data, data_collator=collate)
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    Path(cfg["output_dir"], "eval_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def generate(cfg, prompt, base_only):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"] if base_only else cfg["output_dir"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"])
    if not base_only:
        model = PeftModel.from_pretrained(model, cfg["output_dir"])
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    messages = [{"role": "system", "content": cfg.get("system_prompt", SYSTEM)}, {"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(output[0, inputs.shape[-1]:], skip_special_tokens=True))


def evaluate_intents(cfg, base_only):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    train_rows, validation_rows = splits(cfg)
    test_rows = read_examples(cfg["test_file"])
    validate_splits(train_rows + validation_rows, test_rows)
    labels = sorted({row["response"] for row in train_rows})
    if any(row["response"] not in labels for row in validation_rows + test_rows):
        raise ValueError("Validation/test label missing from training data")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"] if base_only else cfg["output_dir"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"])
    if not base_only:
        model = PeftModel.from_pretrained(model, cfg["output_dir"])
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    predictions = []
    for row in test_rows:
        messages = [{"role": "system", "content": cfg.get("system_prompt", SYSTEM)}, {"role": "user", "content": row["prompt"]}]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        raw = tokenizer.decode(output[0, inputs.shape[-1]:], skip_special_tokens=True).strip()
        predictions.append({"id": row.get("id"), "prompt": row["prompt"], "expected": row["response"], "raw_output": raw, "predicted": raw if raw in labels else "INVALID_OUTPUT"})
    accuracy = sum(p["expected"] == p["predicted"] for p in predictions) / len(predictions)
    per_class = {}
    for label in labels:
        tp = sum(p["expected"] == label and p["predicted"] == label for p in predictions)
        fp = sum(p["expected"] != label and p["predicted"] == label for p in predictions)
        fn = sum(p["expected"] == label and p["predicted"] != label for p in predictions)
        per_class[label] = {"precision": tp / (tp + fp) if tp + fp else 0, "recall": tp / (tp + fn) if tp + fn else 0, "support": tp + fn}
    result = {"accuracy": accuracy, "per_class": per_class, "predictions": predictions}
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / ("base_test_results.json" if base_only else "adapter_test_results.json")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Accuracy: {accuracy:.3f}; predictions and per-class metrics: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/sft.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    sub.add_parser("train")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--base-only", action="store_true")
    infer = sub.add_parser("generate")
    infer.add_argument("--prompt", required=True)
    infer.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "validate":
        train_rows, eval_rows = splits(cfg)
        print(f"Valid: {len(train_rows)} training and {len(eval_rows)} validation examples")
    elif args.command == "train":
        train(cfg)
    elif args.command == "evaluate":
        evaluate_intents(cfg, args.base_only)
    else:
        generate(cfg, args.prompt, args.base_only)


if __name__ == "__main__":
    main()
