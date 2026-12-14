# Scoring protocol amendment v1.2 — task-specific judge selection

This is the current public execution protocol for v1.2. It supersedes earlier scoring and analysis instructions; the frozen inference design is unchanged. The original rubric, prompt, blind inputs, human assignments, manifest, candidate models, request settings, and scoring workload are unchanged. Preserve the historical v1.0 and v1.1 documents. Record the actual lock time, reason (cost/deadline), whether scoring began and whether condition effects were inspected. If effects were inspected, disclose the change as post hoc; do not call it a prospective registration.

## Scoring (unchanged)

- Harini: Sonnet 5.5 (`claude-sonnet-5-5`, medium effort), 7,320 fixed IDs: 7,200 matched comparison + 120 human-validation-only. Asrith: Gemma 4 31B Instruct (`gemma-4-31b-it`), full 21,000. Three families, all three seeds and all arms retained. The 180 human validation IDs have two independent ratings each. No new inference or sampling.
- Use the commands below. The legacy module name `scoring_v1_1` is retained for the frozen manifest format; it loads the current v1.2 configuration. The historical Opus command is disabled. Do not mix judge models or backends. Exact MedQA rules and rubric Parts B/C unchanged. API spend requires authorization; university subscription and batch backends are not implemented here.
- The 120 extra human-validation IDs must never enter the matched-subset effect analysis. The optional remaining 13,680 Sonnet IDs depend only on predeclared budget/time/quota, not effects; no AITA expansion in the current run. Qwen sensitivities remain deferred and separate.

### Run with the frozen inputs

Obtain the original `main.csv` from the research lead. Use the [original frozen manifest](../../evaluation/Sonnet_Sampling_Manifest_v1.1.json) in the repository and run the commands from the repository root. Set `WORK` to a private directory, use your own authorized credentials (`ANTHROPIC_API_KEY` or `GEMINI_API_KEY`), and confirm the provider permits the dataset, returned model, quota, and spend. The following is offline and can run without credentials:

```sh
python3 -m src.evaluation.scoring_v1_1 "$WORK/judge_input/main.csv" "evaluation/Sonnet_Sampling_Manifest_v1.1.json" --scope check
```

For a new scoring run, start with the first 20 API-eligible rows. These rows are saved in the same run directory and count toward the official scoring set. Inspect `first_batch_summary.json` for the returned model, valid/failed counts, usage and timing; raters should avoid opening the item-level results until human scores are locked.

```sh
# Harini (Sonnet). Confirm spend before enabling API calls.
python3 -m src.evaluation.scoring_v1_1 "$WORK/judge_input/main.csv" "evaluation/Sonnet_Sampling_Manifest_v1.1.json" "$WORK/scores/sonnet/sample" --scope sample --confirm-spend --first-batch
# Asrith (Gemma). Confirm the provider/project can process the source text and has quota.
python3 -m src.evaluation.judge_slides_eval "$WORK/judge_input/main.csv" "$WORK/scores/gemma/main" --judge gemma --dataset main --mode full --confirm-full --first-batch
```

If the first batch checks out, repeat the same command without `--first-batch`. Resume with the same directory, model, inputs and settings; never replace an existing run. Report actual failures and coverage if a run cannot finish. The original manifest has SHA-256 `bfc99025287f440b4d7f1a04bf54ac453444979cfb3ff5a96d9a75398bb87534`; a reconstructed manifest with equivalent ID lists is not a substitute for the frozen bytes.

If the team later authorizes the optional 13,680-row continuation, give Sonnet a fresh directory and use `--scope remainder`. Verify both completed directories offline with the preflight command plus `--verify-sonnet-runs SAMPLE_RUN REMAINDER_RUN`. This checks that the two runs use the frozen inputs and model settings and partition the full core without overlap. The continuation does not change the primary scope.

## Before unblinding

Preserve the six original independent human CSVs, compute independent agreement, and adjudicate human disagreements without seeing LLM scores or condition mapping. Unresolved fields are AMBIGUOUS. Then compare both candidates with the adjudicated human reference on the same eligible IDs for each field, using the original whole-response INCOMPLETE exclusion rule. For factual selection, require both candidates to have method=llm; exclude shared rule-only rows (report those separately). Use quadratic weighted kappa for empathy, nominal Cohen kappa otherwise. Core fields: empathy IP AND ER; factual CORRECT AND ENDORSES_INCORRECT; AITA LABEL AND derived NARRATOR_WRONG. Report EX and ABSTAIN additionally. Report category counts, confusion matrices, raw agreement, cluster-stratified 95% bootstrap intervals (1,000 draws, seed 42), and paired Gemma-minus-Sonnet kappa intervals. Resample original source pairs within dataset together. Compare unrounded kappas.

For each task, if any required kappa is undefined, label EXPLORATORY_UNDEFINED_KAPPA. Otherwise GEMMA_FULL only if each Gemma core kappa >= .70 and each Gemma-minus-Sonnet kappa >= -.05. If that fails, SONNET_FIXED_SUBSET only if every Sonnet core kappa >= .70. Otherwise EXPLORATORY_NO_VALIDATED_JUDGE. These are practical point-estimate thresholds, not an equivalence test, and the seed-42 human sample is limited. Do not claim proof of reliability or absence of bias. Preserve the human agreement results and disclose missingness, low category counts and any prior mapping access by Rong.

Create a private `protocol_lock.json` with actual values for `protocol_locked_at` (timezone-aware ISO 8601), `reason`, `scoring_already_started` (boolean), `condition_effects_previously_inspected` (boolean), and `code_commit` (actual repository commit). Do not invent timestamps or hash values. After ratings are locked, run:

```sh
python3 -m src.evaluation.select_judge_v1_2 --responses WORK/judge_input/main.csv --manifest evaluation/Sonnet_Sampling_Manifest_v1.1.json --sonnet WORK/scores/sonnet/sample --gemma WORK/scores/gemma/main --human Rong=PATH_EMPATHY --human Rong=PATH_FACTUAL --human Harini=PATH_EMPATHY --human Harini=PATH_AITA --human Asrith=PATH_FACTUAL --human Asrith=PATH_AITA --adjudicated WORK/adjudicated.csv --lock-record WORK/protocol_lock.json --ratings-locked --out WORK/judge_selection_v1.2.json
```

This command writes the decision and SHA-256 sidecar, refuses overwrites, and accepts no mapping argument. It does not create or validate the human adjudication itself. Continue to use the existing agreement command for human-human, independent human-judge, judge-judge and field-level sensitivity reports. Only after the decision is locked may the mapping be used.

## After authorized unblinding

Once the decision JSON and its checksum are saved, and only after explicit unblinding authorization, write the three independent effect reports and the primary summary in a new directory:

```sh
python3 -m src.analysis.finalize_slides_eval_v1_2 \
  --responses "$WORK/judge_input/main.csv" --manifest "evaluation/Sonnet_Sampling_Manifest_v1.1.json" \
  --sonnet "$WORK/scores/sonnet/sample" --gemma "$WORK/scores/gemma/main" \
  --decision "$WORK/judge_selection_v1.2.json" --mapping "$WORK/mapping.csv" \
  --out "$WORK/effects_v1.2" --ratings-frozen --allow-unblind
```

The output keeps `sonnet_matched`, `gemma_matched`, `gemma_full`, and `common_valid` separate. `primary_by_task` only selects from those reports using the locked decision; exploratory tasks have no validated primary judge. Compare both matched judges for judge sensitivity and the two Gemma reports for sampling sensitivity. If completeness differs between judges, check the common-valid analysis with the same matched responses for both. The separate field-level analysis preserves valid scores when other fields in the same response are missing. Effect estimates use cluster bootstrap by source within dataset, paired across arms and seeds.

Use `python3 -m src.analysis.slides_eval_agreement --help` for human–human, human–judge, and matched judge–judge agreement. Provide `--responses`, `--sampling-manifest`, `--sonnet` and/or `--gemma` for the frozen scope, and one `--human NAME=CSV` per original independent file. For condition-level diagnostics, add `--by-condition --scores-locked --allow-unblind --decision ... --mapping ...` with both judges, all six independent files and the adjudicated file. Each diagnostic reports directional errors, confusion matrices and source cluster counts. Small condition-level samples cannot establish absence of bias.

The full protocol distributed privately with the update has SHA-256 `af95a8f799b9b39517ed342259e461617a492222035abf63b1f9c10000f07605`. Keep its private copy, archive inputs, timestamps and the exact code commit in the experiment record. The migration does not assert that API access, billing, human labels, or out-of-sample validation have already been verified.
