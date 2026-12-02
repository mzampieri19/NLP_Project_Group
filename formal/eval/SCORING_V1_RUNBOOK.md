# Evaluation runbook — v1.2

Follow [the v1.2 protocol and commands](SCORING_V1_2_AMENDMENT.md). The [frozen rubric](evaluation_rubric_v1.0-final.md) still supplies Parts B and C verbatim. Its original Part A and the older [v1.1 amendment](SCORING_V1_1_AMENDMENT.md) are historical. Do not use the historical Opus command.

- **Harini:** human empathy and AITA ratings; Sonnet scores the fixed 7,320-row union.
- **Asrith:** human factual and AITA ratings; Gemma scores the full 21,000 core rows.
- **Rong:** human empathy and factual ratings; preserve independent labels and coordinate adjudication before the blind task-level decision.

Use the original `main.csv`, the exact private `Sonnet_Sampling_Manifest_v1.1.json` from the migration package, and unchanged human sheets. A 7,320-row convenience CSV can be verified against the original with `--sample-csv`; it does not replace the original `main.csv` and manifest for scoring provenance. Keep the full private protocol, original manifest, source rows, model mapping, credentials and scores outside the public repo.

The two Qwen sensitivity exports are separate and deferred. Before authorizing any analysis, retain the locked decision and its SHA-256 sidecar. Current commands check that both judge runs still match it. A task with an exploratory decision has no selected primary report.
