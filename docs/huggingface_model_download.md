# Download a Hugging Face model for SeniorCare SFT

The project is configured to use `Qwen/Qwen2.5-0.5B-Instruct`. It is already cached in `outputs/huggingface` from the previous training run. The steps below also work on a new machine with internet access. This checkpoint is instruction-tuned; if you require a pretrained base checkpoint, select a compatible causal language model and update the configuration and LoRA targets as appropriate.

## 1. Open a terminal in the project

```bash
cd /Users/kabilansubramaniam/Documents/Workspace/AgenticAI_Wk5_FineTuning_Models
```

## 2. Create and activate the virtual environment

The environment already exists if you are continuing on this machine. Run the creation command only if `.venv` does not exist.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install the project dependencies

```bash
python -m pip install -e .
```

This installs PyTorch, Transformers, PEFT, and the Hugging Face Hub command-line tool. Downloading packages requires internet access.

## 4. Set the model cache directory

```bash
export HF_HOME="$PWD/outputs/huggingface"
```

Run this command each time you open a new terminal before using the cached model. The cache lives in the project output directory and is ignored by Git.

## 5. Download the model and tokenizer

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct
```

The command downloads the repository into the Hugging Face cache and prints the snapshot location. It normally reuses files already present in the cache. For a different model, review its Hugging Face model card, license, hardware requirements, chat template, and LoRA-compatible module names before updating `model_name` and `lora_target_modules` in `config/intent_sft.yaml`.

Some models require a Hugging Face account, acceptance of the model's access terms on its model page, and authentication. For those models use `hf auth login` and follow the interactive prompt; keep your token private. The configured Qwen model has already been downloaded in this project.

## 6. Verify that the cached model loads without internet

```bash
HF_HUB_OFFLINE=1 python -c 'from transformers import AutoTokenizer, AutoModelForCausalLM; name="Qwen/Qwen2.5-0.5B-Instruct"; tok=AutoTokenizer.from_pretrained(name, local_files_only=True); model=AutoModelForCausalLM.from_pretrained(name, local_files_only=True); print("Model loaded:", name, "| parameters:", sum(p.numel() for p in model.parameters()))'
```

The verification loads the model into memory. If it reports missing files, check `HF_HOME` and rerun the download while connected to the internet.

## 7. Train or use the model

```bash
seniorcare-sft --config config/intent_sft.yaml train
seniorcare-sft --config config/intent_sft.yaml evaluate
seniorcare-sft --config config/intent_sft.yaml generate --prompt "I need a ride to my appointment"
```

The first command trains a new adapter and writes results under `outputs/seniorcare-intent-sft`. The previously trained adapter is already in that directory; training again may overwrite files or reuse checkpoint names. Generation without training uses the existing adapter. The base model remains in the Hugging Face cache; the LoRA adapter is separate and needs the base model to run.
