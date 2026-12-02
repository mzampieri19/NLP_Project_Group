# Evaluation materials

**Current protocol: [v1.2](../formal/eval/SCORING_V1_2_AMENDMENT.md).**

Use the [frozen scoring rubric v1.0-final](../formal/eval/evaluation_rubric_v1.0-final.md) for both human and LLM scoring. The [SHA-256 file](../formal/eval/evaluation_rubric_v1.0-final.sha256) verifies the exact text.

## Human blind ratings

See the [submission status](HUMAN_RATINGS_STATUS.md) for recorded coverage and rating provenance.

Read B0 and the sections for your two tasks. Use the two assigned 60-row CSVs from the course team. Each CSV contains the inputs, model responses, and columns to fill. Rate independently and return the completed CSVs privately to Rong. You do not need an API key or the full inference export.

| Rater | Tasks |
| --- | --- |
| Rong | Empathy (B1), factual (B2) |
| Asrith | Factual (B2), AITA (B3) |
| Harini | Empathy (B1), AITA (B3) |

The earlier [rating guide](Human_Evaluation_Instructions.md) and [blank CSV](human_evaluation_template.csv) are retained for reference. Use the v1.0-final files for this round.

## LLM judging

See [Asrith's submission summary](ASRITH_EVALUATION_SUMMARY.md) for verified coverage and the actual model used.

Follow the [v1.2 runbook and commands](../formal/eval/SCORING_V1_2_AMENDMENT.md) and [candidate configuration](../formal/eval/judge_v1.2.json). Harini runs Sonnet on the fixed 7,320 responses (7,200 for matched effects, plus 120 for human validation only); Asrith runs Gemma on all 21,000 core responses. The task-level primary judge is chosen from common valid adjudicated human labels in the blind data. Use the [original frozen Sonnet sampling manifest](Sonnet_Sampling_Manifest_v1.1.json) from this directory. It lists anonymous response IDs, including the human-validation subset. Qwen sensitivity exports remain separate and deferred.

See [data sources](DATA_SOURCES.md) for dataset links, release notes, and how the evaluation inputs were constructed.

For reproduction, see the [frozen protocol](../docs/SLIDES_EVAL_4058_PROTOCOL.md), [runbook](../docs/SLIDES_EVAL_4058_RUNBOOK.md), and [generation integrity record](../config/formal_sft_4058/evaluation_run_status.json). The integrity record lists input and archive checksums, expected response counts, and coverage checks for the 21,000 core responses and 9,800 supplemental Qwen responses. Generation is complete; those counts do not represent completed ratings.

This public repository hosts the rubric, code, and documentation. The ready-to-fill sheets and full blind inputs include source text and are managed separately for course use; see the [dataset release notes](DATA_SOURCES.md). If your files are missing, contact Rong. Use the [download checksums](BLIND_INPUTS.sha256) to verify files received separately. Keep completed human scores, judge output, and the condition key out of the public repository during blind scoring.
