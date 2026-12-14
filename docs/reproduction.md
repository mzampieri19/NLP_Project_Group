# Reproduction

Run commands from the repository root with Python 3.11 for local checks. The
[main results guide](../results/main/README.md) describes the analysis output.

## Data preparation

Run `make setup` and `make help` to see the available targets. See the
[data access guide](data-access.md) for source locations and access conditions.
With `data/ESConv.json` in place, `make extract-turns` obtains the official
EmpatheticDialogues archive as needed and extracts turns from both corpora.
`make source-qc` and `make sample-formal` apply source filters and sampling.
`make generate-formal`, `make qc-formal`, and `make export-formal` generate,
check, and export matched rewrites. Rewrite generation requires an OpenAI API key.

## Training and inference

Use the [training runbook](MODAL_SFT_4058_RUNBOOK.md) for the locked LoRA environment,
model preparation, and verification. The trainer and configs are in
[`src/training/`](../src/training) and [`config/training/`](../config/training).
GPU launchers in [`scripts/modal/`](../scripts/modal) use module mode, for example
`modal run -m scripts.modal.modal_sft_4058::status`. Use the
[inference runbook](SLIDES_EVAL_4058_RUNBOOK.md) for the frozen evaluation inputs and
prediction export.

## Scoring and analysis

See the [evaluation protocol](../evaluation/README.md) for rubrics and the final
scoring amendment. Use the [scoring runbook](../evaluation/protocol/SCORING_V1_RUNBOOK.md)
with the matching input and scoring manifests. The primary contrasts use
`python -m src.analysis.analyze_slides_eval`. The acknowledgment analysis uses
`python -m src.analysis.analyze_judge_supplement`. Each module accepts `--help`.
Full reruns require the original experiment inputs and access to the relevant
models and judge providers.

## Offline tests

Install the training test dependencies with the versions in
[`config/requirements/sft-4058.txt`](../config/requirements/sft-4058.txt) plus pytest. Run
`python -m pytest -q` from the repository root. GitHub Actions uses the CPU build
of Torch and runs the tests with Hugging Face access disabled.
