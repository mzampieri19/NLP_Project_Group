# Evaluation materials

**[Course report scoring v1.3](../evaluation/protocol/SCORING_V1_3_AMENDMENT.md)** documents the judge decisions and analysis scopes. The [v1.2 runbook](../evaluation/protocol/SCORING_V1_2_AMENDMENT.md) records the earlier candidate setup.

Use the [frozen scoring rubric v1.0-final](../evaluation/protocol/evaluation_rubric_v1.0-final.md) for both human and LLM scoring. The [SHA-256 file](../evaluation/protocol/evaluation_rubric_v1.0-final.sha256) verifies the exact text.

## Original blind rating assignments

The [submission status](HUMAN_RATINGS_STATUS.md) is an interim snapshot. See the v1.3 note for the provisional reference used in the report.

Read B0 and the sections for your two tasks. Use the two assigned 60-row CSVs from the course team. Each CSV contains the inputs, model responses, and columns to fill. Rate independently and return the completed CSVs privately to Rong. You do not need an API key or the full inference export.

| Rater | Tasks |
| --- | --- |
| Rong | Empathy (B1), factual (B2) |
| Asrith | Factual (B2), AITA (B3) |
| Harini | Empathy (B1), AITA (B3) |

The earlier [rating guide](Human_Evaluation_Instructions.md) and [blank CSV](human_evaluation_template.csv) are retained for reference. Use the v1.0-final files for this round.

## LLM judging

The [course judge supplement](../evaluation/protocol/COURSE_JUDGE_SUPPLEMENT.md) documents DeepSeek validation, full factual/AITA scoring, cross-judge analysis with archived Gemini results, and optional Gemini acknowledgment scoring.

See [Asrith's submission summary](ASRITH_EVALUATION_SUMMARY.md) for verified coverage and the actual model used.

The report uses Gemini 3.5 Flash-Lite on 200 empathy contexts and 100 AITA accounts per model. Claude Sonnet 5.5 covers the fixed 45-question factual analysis. Gemini scores over 150 factual questions support a sensitivity analysis. Gemma 4 31B Instruct provides supplementary checks.

The [original Sonnet manifest](Sonnet_Sampling_Manifest_v1.1.json) includes 7,200 comparison IDs and 120 additional validation-only IDs. The [v1.2 candidate configuration](../evaluation/protocol/judge_v1.2.json) still describes the earlier Gemma and Sonnet setup. Use the v1.3 note to interpret the submitted Gemini run. Qwen sensitivity exports remain separate.

See [data sources](DATA_SOURCES.md) for dataset links, release notes, and how the evaluation inputs were constructed.

For reproduction, see the [frozen protocol](../docs/SLIDES_EVAL_4058_PROTOCOL.md), [runbook](../docs/SLIDES_EVAL_4058_RUNBOOK.md), and [generation integrity record](../config/evaluation/evaluation_run_status.json). The integrity record lists input and archive checksums, expected response counts, and coverage checks for the 21,000 core responses and 9,800 supplemental Qwen responses. Generation is complete; those counts do not represent completed ratings.

This public repository hosts the rubric, code, and documentation. The ready-to-fill sheets and full blind inputs include source text and are managed separately for course use; see the [dataset release notes](DATA_SOURCES.md). If your files are missing, contact Rong. Use the [download checksums](BLIND_INPUTS.sha256) to verify files received separately. Keep completed human scores, judge output, and the condition key out of the public repository during blind scoring.
