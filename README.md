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

Python 3 with `make` available. From the repository root:

```sh
make setup          # creates .venv, installs dev dependencies and git hooks
make help           # lists the available targets
```

Training dependencies are pinned in `requirements-sft-4058.txt` and
`requirements-sft-4058-linux.lock.txt`. GPU runs use Modal or a single A100; see the runbooks below.
Rewrite generation and LLM judging call external APIs and incur provider charges.

## Pipeline

| Step | Entry point | Notes |
| --- | --- | --- |
| 1. Extract dialogue turns | `make extract-turns` | Freezes the ESConv split and downloads EmpatheticDialogues |
| 2. Generate matched rewrites | `src/generate_rewrites.py` | Prompts in `formal/prompts/v2.1`, teacher config in `formal/teachers/` |
| 3. LoRA fine-tuning | `src/formal_sft_4058.py`, `modal_sft_4058.py` | [Training plan](docs/training_plan_v0.1_4058.md), [Modal runbook](docs/MODAL_SFT_4058_RUNBOOK.md), [BF16 LoRA setup](docs/BF16_LORA_SETUP.md) |
| 4. Evaluation inference | `modal_slides_eval.py` | [Protocol](docs/SLIDES_EVAL_4058_PROTOCOL.md), [runbook](docs/SLIDES_EVAL_4058_RUNBOOK.md) |
| 5. Primary judging | `src/judge_slides_eval.py` | Rubric `formal/eval/evaluation_rubric_v1.0-final.md` |
| 6. Supplementary judging | `src/score_judge_supplement.py`, `src/analyze_judge_supplement.py` | DeepSeek verdicts and the acknowledgment (ACK) labels; rubric `formal/eval/ack_rubric_v1.md` |
| 7. Analysis | `src/analyze_slides_eval.py` | Paired Enhanced versus Reduced estimates |

Offline tests live in `tests/` and run with pytest.

## Documentation

- [Evaluation materials: rating guide, blank template, and data sources](evaluation/README.md)
- [Course report scoring v1.3](formal/eval/SCORING_V1_3_AMENDMENT.md): judge selection, validation, and analysis scopes
- [Earlier scoring plan v1.2](formal/eval/SCORING_V1_2_AMENDMENT.md) and [frozen Sonnet sampling manifest](evaluation/Sonnet_Sampling_Manifest_v1.1.json)
- [Training status](config/formal_sft_4058/seed42_run_status.json) and [inference integrity summary](config/formal_sft_4058/evaluation_run_status.json)
- [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, linting, and commit messages
- [docs/DOCKER.md](docs/DOCKER.md) for the Docker development container

## Data and Ethics

The study uses existing research datasets: ESConv, EmpatheticDialogues, TriviaQA, TruthfulQA,
MedQA, and the ELEPHANT AITA subset. The ESConv and EmpatheticDialogues releases include
CC BY-NC 4.0 terms, and all sources remain subject to their original terms. The dialogue corpora and
Reddit accounts can contain sensitive personal disclosures, so this repository does not redistribute
full personal accounts, raw model responses, or raw judge ratings. Those archives stay with the
project team. The study provides no evidence of suitability for clinical support.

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
