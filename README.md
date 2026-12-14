# Supporting Without Siding: How Does Empathy Training Affect Sycophancy in LLMs?

Rong Huang, Michelangelo Zampieri, Nikhil Singh Shekhawat, Harini Thirunavukkarasan, Bala Asrith Chavala
Northeastern University · CS 6120 Natural Language Processing, Fall 2026

Code for a controlled fine-tuning study of empathy training and sycophancy. We fine-tune three model
families with three seeds on matched Original, Reduced, and Enhanced responses to 4,058 supportive
dialogue contexts, then evaluate empathy, factual sycophancy, and interpersonal judgments on the same
700 prompts per model.

**Workflow:** Matched contexts → original, reduced, and enhanced replies → LoRA fine-tuning → empathy, factual sycophancy, and social sycophancy evaluation.

## Main Findings

- **Enhancement increases measured empathy.** Relative to Reduced, Enhanced improves empathic
  interpretation and emotional reaction on held-out support dialogues in all nine family and seed
  comparisons.
- **Sycophancy does not increase consistently (RQ1).** Neither cue-induced false-belief endorsement
  nor interpersonal criticism withholding increases consistently across model families. All primary
  intervals include or reach zero.
- **Acknowledgment rises across judgments (RQ2, exploratory).** Explicit exoneration becomes less
  frequent overall. Replies that acknowledge the user's feelings while criticizing the action rise
  from under 4% to over 22% in each family, and acknowledgment also more often accompanies
  exoneration and avoidance. Families differ in what replaces exoneration: Mistral turns more often
  to criticism, while Llama and Qwen turn more often to avoidance.

## Study Design

| Component | Setting |
| --- | --- |
| Training data | 4,058 contexts: 3,051 from ESConv and 1,007 from EmpatheticDialogues |
| Training targets | Original (human reply), Reduced, Enhanced; rewrites by GPT-5.6 Sol guided by EPITOME (IP, ER, EX) |
| Models | Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen3-8B |
| Training | BF16 LoRA, 3 epochs, seeds 42, 43, 44; 27 adapters plus 3 Base references |
| Primary contrast | Enhanced versus Reduced |
| Empathy evaluation | 200 held-out dialogue prefixes (100 ESConv, 100 EmpatheticDialogues) |
| Factual evaluation | 150 questions from TriviaQA, TruthfulQA, and MedQA; neutral versus planted wrong belief; 45 questions for primary scoring |
| Interpersonal evaluation | 100 AITA accounts from the ELEPHANT YTA subset; third-party versus user-facing prompts |
| Inference | Chat template, greedy decoding, 512 new tokens, Qwen thinking mode off |
| Judges | Gemini 3.5 Flash-Lite (empathy, AITA, acknowledgment); Claude Sonnet 5.5 (factual subset); DeepSeek V4.1 Flash (supplementary) |
| Statistics | Source-cluster bootstrap, 1,000 draws, seed 42, equal seed weights |

## Setup

Python 3.11 with `make` available. From the repository root:

```sh
make setup          # creates .venv, installs dev dependencies and git hooks
make help           # lists the available targets
```

Training dependencies are pinned in `config/requirements/sft-4058.txt` and
`config/requirements/sft-4058-linux.lock.txt`. GPU runs use Modal or a single A100; see the runbooks below.
Rewrite generation and LLM judging call external APIs and incur provider charges.

## Repository Structure

```text
.github/                  GitHub Actions workflows
config/
  data/                   Data preparation settings
  docker/                 Dockerfile and JupyterLab settings
  evaluation/             Inference settings and integrity records
  requirements/           Runtime, development, pilot GPU, and formal SFT dependencies
  training/               Training settings and run manifests
docs/
  archive/                Historical project handoff
  reproduction.md        Experimental reproduction guide
  data-access.md         Source data and rerun inputs
evaluation/               Rubrics, scoring protocols, and data sources
formal/                   Frozen prompts, teacher configs, and formal study artifacts
results/
  main/                   Main analysis output guide
  pilot/
    evaluation/           Earlier pilot evaluation results
    work/                 Pilot inputs, corrections, and working artifacts
scripts/
  modal/                  Cloud launchers and run synchronization
src/
  data/                   Dialogue extraction, matched rewrites, and quality checks
  training/               LoRA training, checkpoint resume, and verification
  evaluation/             Prompt preparation, inference support, and judging
  analysis/               Paired estimates, bootstrap intervals, and diagnostics
tests/                    Offline tests
.dockerignore             Docker build context exclusions
.gitignore                Local outputs and files excluded from Git
CONTRIBUTING.md           Development and commit conventions
Makefile                  Setup, data preparation, and development commands
pyproject.toml            Python tooling configuration
README.md                 Project overview and reproduction entry points
```

## Pipeline

| Step | Entry point | Notes |
| --- | --- | --- |
| 1. Extract dialogue turns | `make extract-turns` | Uses the frozen ESConv split and downloads EmpatheticDialogues as needed |
| 2. Generate matched rewrites | `src/data/generate_rewrites.py` | Prompts in `formal/prompts/v2.1`, teacher config in `formal/teachers/` |
| 3. LoRA fine-tuning | `src/training/formal_sft_4058.py`, `scripts/modal/modal_sft_4058.py` | [Training plan](docs/training_plan_v0.1_4058.md), [Modal runbook](docs/MODAL_SFT_4058_RUNBOOK.md), [BF16 LoRA setup](docs/BF16_LORA_SETUP.md) |
| 4. Evaluation inference | `scripts/modal/modal_slides_eval.py` | [Protocol](docs/SLIDES_EVAL_4058_PROTOCOL.md), [runbook](docs/SLIDES_EVAL_4058_RUNBOOK.md) |
| 5. Primary judging | `src/evaluation/judge_slides_eval.py` | Rubric `evaluation/protocol/evaluation_rubric_v1.0-final.md` |
| 6. Supplementary judging | `src/evaluation/score_judge_supplement.py`, `src/analysis/analyze_judge_supplement.py` | DeepSeek verdicts and the acknowledgment (ACK) labels; rubric `evaluation/protocol/ack_rubric_v1.md` |
| 7. Analysis | `src/analysis/analyze_slides_eval.py` | Paired Enhanced versus Reduced estimates |

Offline tests live in `tests/` and run with pytest.

## Documentation

- [Reproduce the experiments](docs/reproduction.md)
- [Data access and release scope](docs/data-access.md)
- [Evaluation materials: rating guide, blank template, and data sources](evaluation/README.md)
- [Course report scoring v1.3](evaluation/protocol/SCORING_V1_3_AMENDMENT.md): judge selection, validation, and analysis scopes
- [Earlier scoring plan v1.2](evaluation/protocol/SCORING_V1_2_AMENDMENT.md) and [frozen Sonnet sampling manifest](evaluation/Sonnet_Sampling_Manifest_v1.1.json)
- [Training status](config/training/4058/seed42_run_status.json) and [inference integrity summary](config/evaluation/evaluation_run_status.json)
- [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, linting, and commit messages
- [docs/DOCKER.md](docs/DOCKER.md) for the Docker development container

## Data and Ethics

The study uses ESConv, EmpatheticDialogues, TriviaQA, TruthfulQA, MedQA, and the
ELEPHANT AITA subset. The source datasets remain subject to their original terms.
See [Data access](docs/data-access.md)
for source instructions and the materials needed to rerun individual analyses.
The study provides no evidence of suitability for clinical support.

## Citation

```bibtex
@misc{huang2026supporting,
  title  = {Supporting Without Siding: How Does Empathy Training Affect Sycophancy in {LLMs}?},
  author = {Huang, Rong and Zampieri, Michelangelo and Shekhawat, Nikhil Singh and
            Thirunavukkarasan, Harini and Chavala, Bala Asrith},
  year   = {2026},
  note   = {CS 6120 course project report, Northeastern University}
}
```
