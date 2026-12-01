# Scoring v1.0-final

The frozen rubric is `evaluation_rubric_v1.0-final.md`; verify the supplied SHA-256 before any processing. Claude Opus 5.5 (`claude-opus-5-5`, medium effort) is the primary judge. Gemma 4 31B Instruct (`gemma-4-31b-it`) is for agreement and robustness only. Exactly parsed MedQA responses use the same deterministic rule in both runs. These are not independent LLM judgments; the agreement script also reports factual judge agreement excluding rule-only rows.

## Blind scoring

1. Obtain `main.csv` and `qwen_cap2048.csv` from the course team and put them under `WORK/judge_input/`. If starting from the verified blind archives instead, run `python3 -m src.prepare_slides_scoring_v1 BLIND_SOURCE NEW_PRIVATE_WORK_DIRECTORY`. It verifies the original archive hashes and stages the same CSVs. It never reads a condition mapping. The human packets preserve the frozen seed-42 samples, adding only `INCOMPLETE` and `NOTE`.
2. Make `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` available by environment or via macOS Keychain generic passwords with those service names. Do not put credentials in the workspace. Before using the Google route, verify that the project supports the specified Gemma model under data-processing terms appropriate for the narratives and that its active quota is sufficient. Google limits sensitive or personal inputs under its [unpaid-service terms](https://ai.google.dev/gemini-api/terms); its [published Gemma prices](https://ai.google.dev/gemini-api/docs/pricing#gemma-4) list free quota and no paid token rate.
3. Once the run and available API budget are confirmed, start the assigned judge on `main` first. The course handoff does not require a separate 20-row pilot. Use your own API key and set `JUDGE` to `claude` or `gemma` as assigned:

   ```sh
   python3 -m src.judge_slides_eval "WORK/judge_input/main.csv" "WORK/scores/$JUDGE/main" \
     --judge "$JUDGE" --dataset main --mode full --confirm-full
   python3 -m src.judge_slides_eval "WORK/judge_input/qwen_cap2048.csv" "WORK/scores/$JUDGE/qwen_cap2048" \
     --judge "$JUDGE" --dataset qwen_cap2048 --mode full --confirm-full
   ```

4. Keep each judge and dataset in its own directory. The runner records the actual model IDs, raw outputs, validated scores, input hashes, temperature handling, usage, and failures. Resume an interrupted run with the same arguments and paths; completed rows are not requested again. Rows exhausting their attempt limit stay in the failure log. Return scores and logs through the course team's restricted channel; do not attach them to a public issue or commit.

## Agreement and post-lock analysis

For agreement, supply the original independent CSVs using `--human NAME=CSV` once per task file. Supply the matching blind `--responses` CSV when comparing both judges. The report joins rater scores by response ID and reports human–human, each human and the adjudicated labels versus Claude and Gemma, and Claude–Gemma comparisons when available. The 95% bootstrap intervals use 1,000 draws with seed 42, resampling source `pair_id` clusters within each dataset so variants and model replies to a source item travel together. Report valid response and cluster counts. The human sample comes from the seed-42 release (including the unseeded Base references), not all 30 configurations. Rong had previously accessed the condition mapping; the supplied human IDs were retained.

Preserve each valid field in the score file. The primary summaries retain the previously specified rule to exclude a response flagged `INCOMPLETE`. The separately labeled `field_level_sensitivity` summaries keep observed fields and exclude only outcomes whose required scores are missing. In the matched Claude analysis, an outcome still requires its relevant variants and both Enhanced and Reduced for the same item. Record scoring ambiguities for adjudication without changing the rubric or introducing a new LLM label. An optional future sample enriched for rare labels or disagreements should be reported separately from the frozen human sample.

The condition report for either judge requires `--scores-locked --by-condition` and a separately supplied condition map. Do not pass a map during blind scoring. Condition-specific agreement is descriptive and can have low precision when the number of source clusters is small; it cannot establish absence of judge bias. `python3 -m src.analyze_slides_eval --help` describes the locked Claude-only analysis command. The primary input is the 21,000-response, 512-token greedy release. Run the separate 2,800-response, 2,048-token Qwen greedy sensitivity export on its own. The 7,000-response sampled Qwen release does not replace or pool with either. The analysis uses shared paired bootstrap draws and describes length adjustment as a sensitivity analysis, not a causal estimate. Do not run the analysis until the researcher explicitly authorizes unblinding.
