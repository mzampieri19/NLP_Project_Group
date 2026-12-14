# Scoring protocol amendment v1.1 — 2026-12-01

**Historical reference.** [Protocol v1.2 and its commands](SCORING_V1_2_AMENDMENT.md) are the only current workflow. The v1.1 fixed Sonnet-primary designation and version-specific examples below are superseded. The original v1.1 manifest remains the frozen sampling input.

## Scope and timing
This amendment changes only the judge model, evaluation coverage, and priority. The exact frozen rubric Parts B/C, human packets, source data, and original v1.0 artifacts remain unchanged. Reason: avoid the cost of full Opus scoring under the deadline. Record the amendment time and whether prior scores existed; proceed as a prospective amendment only if condition-level outcomes have not been inspected. Preserve any earlier Opus scores separately; if outcomes were inspected, disclose a post hoc change. No mixing different judge models or unvalidated backends in a score series.

## Fixed design
- Primary: Claude Sonnet 5.5 (`claude-sonnet-5-5`, medium effort), using the original frozen per-response rubric and deterministic exact MedQA rule. Harini scores 7,320 distinct response IDs, of which 7,200 form the primary sample and 120 are human-validation-only.
- Secondary: Gemma 4 31B Instruct (`gemma-4-31b-it`), Asrith scores all 21,000 core responses; the original command and valid existing output remain unchanged.
- Sampling: rank source pair IDs within each dataset by SHA-256 of UTF-8 seed `20261201` + NUL + dataset + NUL + pair_id, then pair_id for tie-breaking. Keep all variants and all 30 configurations for chosen source units. No score or mapping used. Quotas: ESConv 25, ED 25, TriviaQA 15, TruthfulQA 15, MedQA 15, AITA-YTA 50. Total 145 independent source units, 240 prompts, 7,200 primary responses (1,500 empathy, 2,700 factual, 3,000 AITA). All 3 seeds retained. Dataset sampling fractions are equal within a task.
- Human validation: retain all 180 frozen unique response IDs (two independent ratings each), 60 overlap the primary subset; 120 additional rows solely for agreement. Human packets unchanged. Disclose seed-42-only human coverage with unseeded Base and prior mapping access by Rong. For a submission-grade study, extend blinded human validation across seeds and predefine rare-label/condition diagnostics; report the extra validation separately. The budget-driven sample is not a formal power guarantee.
- Main results: Sonnet fixed 7,200 only, paired source-unit bootstrap stratified by dataset, common item draws across arms/seeds, per-family and per-seed estimates; report coverage, denominators and uncertainty. Gemma effect estimates on matched 7,200 and full 21,000 separately. Agreement alone does not establish effect robustness. Human–human, human–judge and judge–judge agreement, raw agreement and kappa, with clustered intervals where supported by existing analysis; judge–judge on the common 7,200. Report rule-only rows and LLM-only agreement separately. Do not pool tasks into an unweighted overall metric.
- Optional Sonnet continuation: 13,680 remaining IDs, decided solely by predeclared available budget, quota or time, never by significance. The 7,200 subset remains primary even if full results are added. The 2,800 Qwen cap and 7,000 official-sampling responses are separate deferred sensitivity sets. No new training or inference.
- Do not use NEU's subscription for scripted scoring without institutional authorization, data clearance, and verification of model/settings and independent calls. The supplied runner uses the authorized API. Claude Code and Batch interfaces are not implemented or validated by this package. No automatic spending.

## Instructions
Run from the repository root after applying the update package. Use the existing private `judge_input/main.csv` and new `Sonnet_Sampling_Manifest_v1.1.json` (do not publicly upload the private data or validation IDs). Replace `WORK` with your private work directory.

No-cost preflight:
```sh
python3 -m src.evaluation.scoring_v1_1 WORK/judge_input/main.csv WORK/Sonnet_Sampling_Manifest_v1.1.json --scope check
```
Harini — confirm budget and authorized API key before execution:
```sh
python3 -m src.evaluation.scoring_v1_1 WORK/judge_input/main.csv WORK/Sonnet_Sampling_Manifest_v1.1.json WORK/scores/sonnet/sample --scope sample --confirm-spend
```
Asrith — original Gemma command, unchanged:
```sh
python3 -m src.evaluation.judge_slides_eval WORK/judge_input/main.csv WORK/scores/gemma/main --judge gemma --dataset main --mode full --confirm-full
```
Resume using exactly the same paths, model settings and IDs. Send complete score directories/logs through approved restricted team channel. Keep human scores independent and do not inspect condition-level effects before score lock.

Agreement (supply each human task CSV separately using `--human NAME=CSV`; add adjudication and by-condition mapping only as authorized after score lock):
```sh
python3 -m src.analysis.slides_eval_agreement --sampling-manifest WORK/Sonnet_Sampling_Manifest_v1.1.json --responses WORK/judge_input/main.csv --claude WORK/scores/sonnet/sample --gemma WORK/scores/gemma/main --human Rong=PATH --human Harini=PATH --human Asrith=PATH --out WORK/agreement.json
```
The three `PATH` examples are placeholders: provide all six actual task files, with names repeated as needed. Use the original locked mapping, never while scoring. Primary analysis:
```sh
python3 -m src.analysis.analyze_slides_eval WORK/judge_input/main.csv WORK/mapping.csv WORK/scores/sonnet/sample WORK/sonnet_primary.json --ratings-frozen --dataset main --judge-model claude-sonnet-5-5 --sampling-manifest WORK/Sonnet_Sampling_Manifest_v1.1.json
```
Gemma matched sample:
```sh
python3 -m src.analysis.analyze_slides_eval WORK/judge_input/main.csv WORK/mapping.csv WORK/scores/gemma/main WORK/gemma_matched.json --ratings-frozen --dataset main --judge-model gemma-4-31b-it --sampling-manifest WORK/Sonnet_Sampling_Manifest_v1.1.json
```
Gemma full:
```sh
python3 -m src.analysis.analyze_slides_eval WORK/judge_input/main.csv WORK/mapping.csv WORK/scores/gemma/main WORK/gemma_full.json --ratings-frozen --dataset main --judge-model gemma-4-31b-it
```
Optional remainder: same Sonnet command but `--scope remainder` and new output directory. Merging the two locked runs for a supplemental full-Sonnet analysis requires explicit ID/hash validation and is not implemented here. The fixed primary subset stays primary.
