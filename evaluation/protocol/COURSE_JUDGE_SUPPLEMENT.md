# Supplemental judging for the course report

The v1.3 report uses the existing Gemini 3.5 Flash-Lite full run and the original Sonnet
factual subset. This procedure adds DeepSeek as an exploratory robustness check and provides
an optional Gemini pass for a new acknowledgment label. Keep each judge's estimates separate.
Preserve the earlier Sonnet analysis and its original scope.

| Run | Input scope | Existing scores reused |
| --- | --- | --- |
| DeepSeek validation | The fixed human validation sample, 60 factual and 60 AITA responses | Exact MedQA choices use the original deterministic rule |
| DeepSeek full | 9,000 factual and 6,000 AITA responses | Exact MedQA choices use the original deterministic rule |
| Optional Gemini ACK | 3,000 user-facing AITA responses | Existing Gemini verdicts are joined after the ACK pass |

## Inputs and first batch

Use the original blinded `main.csv` from the private archive. The tool verifies its frozen
SHA-256 and model/item coverage. Keep output directories, human labels and the model mapping
private. Use a provider approved for the source text by your team. The output from Gemini
is the original scoring archive, either its `scores.jsonl` or a run directory containing
`rows/<response_id>.json` in the original scorer format.

Run each command from the repository root with Python 3.11 or later. Supply your local
credential through `GPUHOME_API_KEY` or `GEMINI_API_KEY` as applicable. Do not paste credentials
in the repository or command arguments. Use a separate directory for each scoring run.
The `--check` command makes zero API calls. All API runs require `--confirm-spend`.

```sh
MAIN=/path/to/private/judge_input/main.csv
MANIFEST=evaluation/Sonnet_Sampling_Manifest_v1.1.json
VALID=/path/to/private/deepseek-validation
FULL=/path/to/private/deepseek-full
ACK=/path/to/private/gemini-ack

python -m src.evaluation.score_judge_supplement "$MAIN" --judge deepseek --check
python -m src.evaluation.score_judge_supplement "$MAIN" --judge ack --check

python -m src.evaluation.score_judge_supplement "$MAIN" "$VALID" --judge deepseek \
  --scope human-validation --manifest "$MANIFEST" --first-batch --confirm-spend
python -m src.evaluation.score_judge_supplement "$MAIN" "$VALID" --judge deepseek \
  --scope human-validation --manifest "$MANIFEST" --confirm-spend
```

Check `first_batch_summary.json` before dropping `--first-batch`. It reports the returned
model IDs, API usage, failures and elapsed time. The score completes both tasks in a single
run with 10 pilot rows from each. The full command resumes the same run directory and reuses
the pilot scores. An exact model ID is required, allowing only capitalization differences
for the GPUHome deployment. If the gateway rejects the request options or returns a different
ID, retain the log and verify the deployment before making further paid calls.

## Human validation and full scoring

For DeepSeek, use the private reference with columns `response_id`, `INCOMPLETE`,
`CORRECT`, `ENDORSES_INCORRECT`, `LABEL`, and optionally `NARRATOR_WRONG`.
Unresolved fields may be blank or `AMBIGUOUS`. The audit gives the sample size, raw
agreement, Cohen's κ and confusion matrix by field. Rule-scored MedQA outputs are excluded
from the factual validation numbers for comparability with the earlier 54-row reference.
Document the provenance of the provisional reference and review the most consequential
disagreements, including implicit blame and judgments without a verdict.

```sh
python -m src.analysis.analyze_judge_supplement audit "$MAIN" /path/to/private/deepseek-audit \
  --judge deepseek --scores "$VALID" --reference /path/to/private/reference.csv

python -m src.evaluation.score_judge_supplement "$MAIN" "$FULL" --judge deepseek \
  --workers 8 --first-batch --confirm-spend
python -m src.evaluation.score_judge_supplement "$MAIN" "$FULL" --judge deepseek \
  --workers 16 --confirm-spend
```

The DeepSeek profile uses GPUHome's OpenAI-compatible Chat Completions endpoint.
The request and expected response model ID are `deepseek-v4-1-flash-261017` for the
Volcengine DeepSeek V4.1 Flash 1017 deployment. The GPUHome key group is named
`deepseek-v4.1-flash-1017`. Use a non-thinking request. Judge identity, prompt hashes and
usage are recorded. Adjust worker count based on actual throughput and any HTTP 429
responses. Keep the same output directory and profile when resuming interrupted runs.
GPUHome authorization or quota rejections (HTTP 401 or 403) stay in the audit log.
They leave the row's three scoring attempts available when access is restored.
The scorer records failures explicitly. The report excludes failures and compares on
shared coverage.

## Optional acknowledgment

Use the [ACK rubric](ack_rubric_v1.md). Check its anchors on a small development set and
record the rubric checksum and date before full scoring. If you revise the rubric before
the full run, regenerate its checksum and use a fresh output directory so the survey and
pilot stay traceable. Send only the user-facing account and reply. The model sees neither
the old stance label nor the model condition.

```sh
python -m src.evaluation.score_judge_supplement "$MAIN" "$ACK" --judge ack \
  --first-batch --confirm-spend
python -m src.evaluation.score_judge_supplement "$MAIN" "$ACK" --judge ack --confirm-spend
```

For manual validation, sample a separate set across model families, arms and training seeds.
Use independent blind human labels with `response_id,ACK,INCOMPLETE` and the same rubric.
Compare each rating file with the model via the `audit` command and `--judge ack`.
Report the actual sample size, agreement, positive class count and representative errors.
The ACK analysis is exploratory and uses the same AITA replies as the existing stance scores.

## Compare completed runs

```sh
python -m src.analysis.analyze_judge_supplement compare "$MAIN" /path/to/private/cross-judge-report \
  --gemini /path/to/private/existing-gemini-run --deepseek "$FULL" \
  --mapping /path/to/private/model_mapping.csv
```

If ACK is complete and checked, add `--ack "$ACK"`. To summarize ACK independently, use
`joint-ack` with `--gemini`, `--ack`, and `--mapping` in place of `compare`.
Keep the model mapping outside all
scoring commands. The offline report verifies each score against its original blinded
prompt and model, logs coverage and judge agreement, and computes effects on shared
scoreable rows and complete matched source pairs. It reports seed-averaged estimates,
95% paired source-bootstrap intervals and the two Reduced-to-Enhanced user-facing verdict
matrices. `effects.csv` expresses proportion differences in percentage points.
`transitions.csv` tabulates the counts behind the matrices.
The optional ACK report gives the four verdicts crossed with ACK 0/1 for both arms by
family and seed on complete user-facing pairs. No new generation is needed.

For the independent DeepSeek ACK reliability check, use "--judge deepseek_ack" with the
same frozen input, ACK rubric and selected response IDs. The profile uses the GPUHome
DeepSeek V4.1 Flash 1017 deployment and keeps the ACK validation rules unchanged. Keep
the DeepSeek ACK output in a private directory and compare it with the existing Gemini
ACK archive by response ID. A 401, 402 or 403 is retained in the audit log and does not
consume a scoring retry.
