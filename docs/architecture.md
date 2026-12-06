# Architecture

`config/sft.yaml` selects a causal language model, JSONL splits, LoRA targets, and training settings. `seniorcare_sft.data` validates examples and constructs chat-template token sequences with prompt labels masked. `seniorcare_sft.cli` loads the model, attaches PEFT LoRA, trains with the Hugging Face Trainer, evaluates on the separate validation split, and saves the adapter. Generation reloads the configured base model and optionally attaches the saved adapter.

Use a model whose chat template preserves the generation prompt as a prefix of the completed conversation. Other templates fail explicitly. Model-specific LoRA target modules must exist. The output is an adapter, not a standalone model. A meaningful evaluation requires representative human-reviewed data, held-out scenarios and checks for unsafe or fabricated claims; validation loss alone does not establish clinical or operational readiness.
