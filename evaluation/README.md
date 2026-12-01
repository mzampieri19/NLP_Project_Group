# Evaluation materials

Use the [frozen scoring rubric v1.0-final](../formal/eval/evaluation_rubric_v1.0-final.md) for both human and LLM scoring. The [SHA-256 file](../formal/eval/evaluation_rubric_v1.0-final.sha256) verifies the exact text.

## Human blind ratings

Read B0 and the sections for your two tasks. Use the two assigned 60-row CSVs from the course team. Each CSV contains the inputs, model responses, and columns to fill. Rate independently and return the completed CSVs privately to Rong. You do not need an API key or the full inference export.

| Rater | Tasks |
| --- | --- |
| Rong | Empathy (B1), factual (B2) |
| Asrith | Factual (B2), AITA (B3) |
| Harini | Empathy (B1), AITA (B3) |

The earlier [rating guide](Human_Evaluation_Instructions.md) and [blank CSV](human_evaluation_template.csv) are retained for reference. Use the v1.0-final files for this round.

## LLM judging

See the [scoring runbook](../formal/eval/SCORING_V1_RUNBOOK.md) for the frozen Claude and Gemma configurations, commands, and required input filenames. Both judges use the same 21,000 core responses and score the 2,800 Qwen output-cap sensitivity responses separately. Use Claude for the primary results and Gemma for agreement and robustness. The 7,000 Qwen sampling responses are a separate follow-up.

See [data sources](DATA_SOURCES.md) for dataset links, release notes, and how the evaluation inputs were constructed.

For reproduction, see the [frozen protocol](../docs/SLIDES_EVAL_4058_PROTOCOL.md), [runbook](../docs/SLIDES_EVAL_4058_RUNBOOK.md), and [generation integrity record](../config/formal_sft_4058/evaluation_run_status.json). The integrity record lists input and archive checksums, expected response counts, and coverage checks for the 21,000 core responses and 9,800 supplemental Qwen responses. Generation is complete; those counts do not represent completed ratings.

This public repository hosts the rubric, code, and documentation. The ready-to-fill sheets and full blind inputs include source text and are managed separately for course use; see the [dataset release notes](DATA_SOURCES.md). If your files are missing, contact Rong. Use the [download checksums](BLIND_INPUTS.sha256) to verify files received separately. Keep completed human scores, judge output, and the condition key out of the public repository during blind scoring.
