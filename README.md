# SeniorCare Connect — supervised fine-tuning

A Week 5 project for supervised fine-tuning (SFT) a local language model for the SeniorCare assistant from the Week 4 project. It loads `Qwen/Qwen2.5-0.5B-Instruct`, trains LoRA adapters on prompt/response examples, evaluates held-out loss, and generates responses with either the base model or the adapter. LoRA trains a small set of adapter parameters; the base weights are not overwritten. See the [PEFT LoRA documentation](https://huggingface.co/docs/peft/en/package_reference/lora).

The included examples are synthetic demonstrations, not a production training set. They teach general response patterns, not live access to patient data, providers, or booking tools. Training does not integrate the resulting model with the Week 4 application or replace its tool and approval safeguards. The Week 4 golden scenarios are evaluation specifications, not verified assistant responses, and are not automatically turned into training targets.

## Intent classification datasets

The [500-row golden test set](data/intent/golden_test.csv) classifies requests into the ten SeniorCare service areas and maps them to the responsible agents in the [intent taxonomy](docs/intent_dataset.md). It is synthetic, template-derived, and requires human review. The ten-area SFT experiment and its splits are described below.

The [intent classification notebook](notebooks/intent_classification_sft.ipynb), existing training and validation CSVs, and `golden_test_legacy.csv` retain the earlier nine-label task-classification example. They are not compatible with the new ten-area test taxonomy.

## Notebook workflow

For a step-by-step workflow using TRL `SFTTrainer` like the example, open [notebooks/seniorcare_sft.ipynb](notebooks/seniorcare_sft.ipynb). From the project root, install `python -m pip install -e ".[notebook]"` and run `jupyter lab`. This notebook uses the same sample data and configuration but saves its adapter separately.

## Setup

Run from the project root with Python 3.10 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
seniorcare-sft validate
seniorcare-sft train
```

The first model run downloads the model and tokenizer from Hugging Face; network access and sufficient storage are required. Check the model card and license before use. CUDA or Apple Silicon MPS will be used when available; CPU training is possible but slow. This is full-precision LoRA, not quantized QLoRA, so memory requirements depend on model and hardware. The default model is a small instruction-tuned checkpoint; set `model_name` in `config/sft.yaml` to a compatible base causal LM with a chat template, and adjust `lora_target_modules` for its architecture. A local model directory also works.

## Use and evaluate

```bash
seniorcare-sft generate --base-only --prompt "Can you book my appointment without approval?"
seniorcare-sft generate --prompt "Can you book my appointment without approval?"
pytest
```

Training writes the adapter, tokenizer, checkpoints, and `eval_metrics.json` under `outputs/seniorcare-lora`. The original base model is required to load the adapter. Evaluation loss is only a diagnostic: compare base and adapter outputs on independent, representative cases, including Week 4 scenarios with verified expected responses, before drawing quality conclusions. The tiny example dataset is intended to verify the workflow, not improve a model reliably.

## Data and configuration

Each UTF-8 JSONL line must contain nonempty `prompt` and `response` strings. Edit the paths and hyperparameters in `config/sft.yaml`; paths are relative to the project root. Keep validation cases independent of training. Validation rejects identical prompts across splits, but does not detect paraphrases or other leakage. Do not include real patient information without appropriate authorization and controls.

Examples are rendered with the model's chat template and a fixed system instruction. Loss is applied only to assistant response tokens, including the template's end-of-message token; prompts are masked. Oversized examples are rejected rather than silently truncated. `validate` checks JSONL and exact prompt overlap offline; token lengths and template compatibility are checked at training time. See [docs/architecture.md](docs/architecture.md).

## Download the Hugging Face model

Follow the [step-by-step model download guide](docs/huggingface_model_download.md) to install dependencies, set the cache location, download, and verify the model.

## Use Llama 3.2 1B Instruct

The [Colab notebook](notebooks/colab_intent_sft.ipynb) defaults to Qwen and also supports `meta-llama/Llama-3.2-1B-Instruct`. Llama is gated: review its [model card and license](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), request access, and log in with a Hugging Face read token after approval. Set `MODEL_CHOICE = "llama"` in the notebook after obtaining Llama access.

For the local CLI, after approving access and running `hf auth login`, use `seniorcare-sft --config config/intent_llama_sft.yaml train`; use the same configuration for `evaluate` and `generate`. The Llama configuration saves to a separate output folder. No Llama training or access approval has been performed by this setup.

## Train with an NVIDIA GPU on Google Colab

Upload [the Colab notebook](notebooks/colab_intent_sft.ipynb) to Colab, select a GPU runtime, and follow its cells. When prompted, upload your labeled CSV; the notebook contains the training code and does not require the project ZIP. It saves results to the Colab runtime by default, with optional Google Drive storage. Download outputs before disconnecting. GPU availability varies and Colab can disconnect.

## Run SFT as one Python program

[train_sft.py](src/train_sft.py) runs CSV validation, stratified splitting, model loading, LoRA SFT, and evaluation without the notebook or the project modules. It uses the project dependencies and runs on CUDA, Apple MPS, or CPU. Run from the project root:

```bash
source .venv/bin/activate
export HF_HOME="$PWD/outputs/huggingface"
python src/train_sft.py --validate-only
python src/train_sft.py --data data/intent/golden_test.csv
```

If needed, install dependencies first with `python -m pip install -e .`. Add `--baseline` to evaluate the base model on the same test split before training; `--help` lists model and training options. Each run creates a new timestamped output folder, including the adapter, tokenizer, splits, predictions, and metrics. `--output-dir` must refer to a new directory. The default source CSV is split into training and test rows, so it is no longer wholly independent; its template-derived examples may produce optimistic evaluation scores. The script uses a reproducible stratified random split, which differs from the subject-block split used by the older CLI.

## Train the ten-area intent classifier

The 500-row `data/intent/golden_test.csv` is the source for this experiment. The preparation script groups its consecutive subject blocks by area, and produces 300 training, 100 validation, and 100 test examples using seed 42. The resulting test split is held out from training; the original 500-row CSV is therefore **not** an entirely held-out golden set for this experiment. Do not use its training rows as test examples. Subject groups differ across splits, but language templates recur and labels are synthetic; obtain independently authored, human-reviewed test data for reliable assessment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/prepare_intent_data.py
export HF_HOME="$PWD/outputs/huggingface"
seniorcare-sft --config config/intent_sft.yaml validate
seniorcare-sft --config config/intent_sft.yaml train
seniorcare-sft --config config/intent_sft.yaml evaluate
seniorcare-sft --config config/intent_sft.yaml generate --prompt "I need a ride to my appointment"
```

The first training run downloads `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face. The model is an instruction-tuned starting checkpoint; replace `model_name` with a compatible base checkpoint if desired. The trainer applies supervised fine-tuning with LoRA and saves the adapter and tokenizer in `outputs/seniorcare-intent-sft`. Evaluate the unchanged checkpoint with `seniorcare-sft --config config/intent_sft.yaml evaluate --base-only`. Evaluation writes predictions, accuracy, and per-class precision and recall; unexpected output counts as an error. Evaluate the fixed configuration on the test set only after tuning. See [intent dataset details](docs/intent_dataset.md).


To run the SFT using train_sft.py file

source .venv/bin/activate
export HF_HOME="$PWD/outputs/huggingface"

# Check the dataset first
python src/train_sft.py --validate-only

# Train and evaluate
python src/train_sft.py --data data/intent/golden_test.csv# AgenticAI_Wk5_ModelFineTuning
