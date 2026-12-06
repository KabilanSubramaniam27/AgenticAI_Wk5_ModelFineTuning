# Execution steps

1. Create and activate a Python virtual environment.
2. Install the project with `python -m pip install -e '.[dev]'`.
3. Review the sample JSONL data and `config/sft.yaml`.
4. Run `seniorcare-sft validate`, then `seniorcare-sft train`.
5. Compare `seniorcare-sft generate --base-only --prompt "..."` with `seniorcare-sft generate --prompt "..."` on held-out cases.
6. Run `pytest` and review evaluation loss and outputs before considering integration.
