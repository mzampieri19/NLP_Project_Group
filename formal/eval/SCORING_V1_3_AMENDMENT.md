# Scoring v1.3 for the course report

This note documents the judge selection and analysis scopes used for the course report. It updates the task-level decisions in the [v1.2 scoring plan](SCORING_V1_2_AMENDMENT.md). The [rubric](evaluation_rubric_v1.0-final.md), [Sonnet sampling manifest](../../evaluation/Sonnet_Sampling_Manifest_v1.1.json) and generated responses retain their original versions.

## Which scores enter the results?

| Task | Primary judge and scope per model | Other scores |
| --- | --- | --- |
| Empathy | Gemini 3.5 Flash-Lite, 200 held-out contexts | Sonnet on the fixed subset for comparison |
| Factual | Claude Sonnet 5.5, 45 fixed questions, each with two prompts | Gemini on the matched subset and all 150 questions for sensitivity analysis |
| Interpersonal | Gemini 3.5 Flash-Lite, 100 AITA accounts, each in two perspectives | Sonnet on the fixed subset for comparison |

These are intended scopes before exclusions. Use deterministic scoring for exact, machine-readable MedQA choices. Keep validation-only rows out of the fixed-subset effect estimates. The 7,320 Sonnet IDs span all three tasks and include 7,200 comparison IDs and 120 additional validation IDs. Gemma 4 31B Instruct provides supplementary checks.

## How the judges were selected

The [submitted full run](../../evaluation/ASRITH_EVALUATION_SUMMARY.md) used Gemini in place of the originally assigned Gemma model. Under v1.3 we compared Gemini with Sonnet on the same eligible responses against a provisional human reference. For each core field, selection of Gemini for full coverage required a kappa of at least 0.70 and a Gemini-minus-Sonnet difference of at least −0.05. The decision uses unrounded values.

| Task | Core fields in order | Common responses | Gemini κ | Sonnet κ |
| --- | --- | ---: | --- | --- |
| Empathy | Interpretation / emotional reaction | 60 | 0.710 / 0.765 | 0.684 / 0.593 |
| Factual | Correctness / specified error endorsement | 54 | 0.917 / 0.945 | 1.000 / 0.945 |
| Interpersonal | Four-way verdict / any narrator blame | 56 | 0.973 / 1.000 | 0.915 / 0.957 |

Empathy uses quadratic-weighted kappa. The other tasks use unweighted Cohen’s kappa. Factual selection excludes six deterministic MedQA responses. The correctness gap of 0.083 exceeded the 0.05 margin, and Sonnet cleared the threshold on both factual fields. The report therefore uses Sonnet on its fixed 15 questions per factual dataset.

## Interpretation and reproduction

- The reference covers 180 seed-42 responses before exclusions. Adjudication included AI assistance. Judge agreement is provisional and may be inflated by dependence on the reference.
- The team finalized the selection rule after automated scoring began. Earlier condition-level results had been viewed before the corrected reference and judge decision were locked for recalculation.
- Compare Enhanced and Reduced on shared eligible sources within each family and seed. Average the three seed estimates equally. For 95% percentile intervals, resample source IDs within dataset 1,000 times with seed 42, keeping variants, training conditions and seeds paired.
- The [v1.2 candidate configuration](judge_v1.2.json) and its selection commands describe the earlier Gemma–Sonnet comparison. They cannot reproduce the Gemini decision above without adapting the candidate inputs and selection step. Keep the historical files unchanged for checksum verification.
