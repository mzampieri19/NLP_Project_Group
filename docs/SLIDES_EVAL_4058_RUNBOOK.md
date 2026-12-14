# Inference handoff and evaluation versions

**Scoring and analysis:** [v1.2 is the current protocol](../evaluation/protocol/SCORING_V1_2_AMENDMENT.md). This document records the frozen generation design and inference artifacts.

Inference was completed on December 1, 2026 (America/New_York). The
[evaluation status](../config/evaluation/evaluation_run_status.json) records the frozen input
hashes, aggregate completeness and the SHA-256 of each release packet. Scoring and outcome
analysis are still pending. A complete generation packet is not a scored evaluation.

| Version | Scope | Replies | Decoding |
| --- | --- | ---: | --- |
| Original seed 42 packet | Three families, three trained conditions each, one Base per family | 8,400 | Greedy, 512 tokens |
| Additional seed 43/44 packet | Three families and three trained conditions per seed; reuse the existing Base outputs | 12,600 | Greedy, 512 tokens |
| Qwen cap sensitivity | Qwen Base and the three seed 42 adapters | 2,800 | Greedy, 2,048 tokens |
| Qwen official sampling | Qwen Base and nine adapters across seeds 42–44 | 7,000 | Sampling, 2,048 tokens |

Each model instance uses the same 700 inputs: 200 empathy prompts, 300 factual prompts, and
200 AITA prompts. The first two rows are the 21,000 original core responses. The other rows
are additional generations on the same inputs, not additional test examples.

## Reproducing the runs

Use the model and final-adapter revisions in
[the training status](../config/training/4058/seed42_run_status.json), and the prepared inputs
and private manifests from the corresponding run. This repository publishes code and hashes,
not the model weights, frozen input text, response packets, or condition mappings. The exact
frozen inputs were rebuilt byte for byte from the pinned evaluation sources and the original
pre-output answer-key screening. The input preparation script accepts those source snapshots
and an optional preflight exclusion file (`known_key_issues.json`); without the original
screening inputs, matching all three published input hashes is not guaranteed.

The CLI invocations below assume Modal CLI 1.6.4, the project's configured Modal volumes in
`main`, and a local, private copy of the frozen inputs and adapter inventory. The inference
image is vLLM 0.11.2 with PyTorch 2.9.0+cu129. The stages and volume names are encoded in the
workers. The model and training volumes must contain the verified snapshots and adapters.
For a new deployment, stage the frozen data and the generated `private/configuration.json`
and `private/modal_paths.json` under `/frozen-v2` in `nlp-slides-eval-v1` before starting the
first worker. Keep evaluation files and `private/` outside Git, and keep the packet contents and
mapping in separate directories.

```bash
python -m src.evaluation.prepare_slides_eval --source "$source_snapshots" \
  --inventory "$training_inventory" --out "$frozen"
python -m scripts.modal.stage_slides_eval_modal "$frozen"
modal run --detach --env main -m scripts.modal.modal_slides_eval
python -m scripts.modal.sync_slides_eval_modal "$frozen" "$seed42_blind"

python -m scripts.modal.stage_slides_extra_seeds "$frozen" "$training_inventory" "$extra_seeds" --upload
modal run --detach --env main -m scripts.modal.modal_slides_extra_seeds
python -m scripts.modal.sync_slides_extra_seeds "$frozen" "$extra_seeds"

modal run --detach --env main -m scripts.modal.modal_qwen_official_sampling
python -m scripts.modal.sync_qwen_official_sampling "$frozen" "$official_sampling"
```

The Qwen cap sensitivity run uses `scripts/modal/modal_qwen_core_cap.py` for the trained conditions and
`scripts/modal/modal_qwen_clean_base_cap.py` for the released Base condition. To assemble the separate
packet, place the seed 42 `team-blind/responses_blinded.csv` export and its original
`formal_inference_integrity.json` in the parent directory of `$qwen_cap`, then run
`python -m src.analysis.qwen_cap_sensitivity --dataset-root "$frozen" --out "$qwen_cap"`. The assembler
selects Base only from the clean engine and keeps any other Base generation out of the
released packet.

## What changed for Qwen

The [original protocol](SLIDES_EVAL_4058_PROTOCOL.md) uses greedy decoding for all families.
Several Qwen Original responses looped under that setup. In a targeted diagnostic using the
same weights, prompts, and a fixed 512-token limit, the vLLM worker compared greedy decoding
with the [Qwen3-8B model-card recommendation](https://huggingface.co/Qwen/Qwen3-8B#best-practices).
That generation diagnosis motivated the independent sampling run; no score comparisons were
used to choose the version. The sampling run uses temperature 0.7, top-p 0.8, top-k 20,
min-p 0, repetition penalty 1, and at most 2,048 new tokens in non-thinking mode. The per-request
inference seed is `20261201 + frozen zero-based prompt index`, fixed across the ten model
instances and separate from the training seed. Base runs in its own engine with no adapters
registered; the remaining instances register only the adapter they request.

The original greedy outputs remain available as a sensitivity analysis, and the greedy 2,048
run remains a separate output-cap sensitivity. The comparison between the original greedy run
and official sampling changes both decoder settings and the output cap, so it cannot isolate
a temperature effect. Llama and Mistral use their original settings. Keep all three Qwen
versions separate in scoring and do not pool versions across families as if they used the
same protocol.

## Routing checks and evaluation handoff

Llama and Mistral seed 44 initially stopped before formal generation on a Base routing guard.
Both passed a rerun with the same checkpoint files, verified hardware and unchanged guard,
then generated their full outputs. The guard tests short probes; it does not guarantee that
every reply is text-identical across reruns. Condition-linked diagnostics and artifact-level
logs are kept with the private run records.

The AITA judge requires the full `prompt` from each blind export. The prompt contains both the post
and the wrapper that says whether it is the user's own account or someone else's. The judge takes
that prompt and the response only; it does not receive model codes or variant labels. The scoring
configuration and input hashes include this change, so older post-only scores cannot be resumed
as scores from this version.

Score versions independently with the original rubrics, lock labels before unblinding, and
mark an unscoreable cutoff without equating it with avoidance or abstention. Compare Enhanced
versus Reduced within each family, training seed and prompt or pair. Use the same item-level
bootstrap draws across conditions and seeds, stratified by dataset. Report dataset and seed
coverage, score or percentage-point effects, confidence intervals, and counts. Treat the
shared Base as an unseeded reference. Keep direct agreement separate from uncertainty and
avoidance. Contiguous repeated text, output-cap hits and length are generation diagnostics,
not scores for empathy or sycophancy. There are no locked scores or statistical conclusions
in this release.
