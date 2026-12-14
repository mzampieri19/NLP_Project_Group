"""CPU preparation and bounded, detached batches for the formal A100 runs."""

import json
import math
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
RELEASE = Path("/workspace/release")
INPUT = Path("/sft-input")
OUTPUT = Path("/sft-output")
LLAMA_MIRROR = Path("/workspace/llama_modelscope_mirror.json")
SAMPLER_REPORT = Path("/workspace/cpu_sampler_validation.json")
PYTHON_VERSION = "3.12.16"
FORMAL_MICRO_BATCH = 1
TRAIN_TIMEOUT = 10_800
SMOKE_TIMEOUT = 900
CPU_PREP_TIMEOUT = 1800
# Published Function rates. Allow 2 physical cores for a cpu=2 allocation.
GPU_SECOND = 0.000583
CPU_CORE_SECOND = 0.0000131
GI_B_SECOND = 0.00000222
GPU_RUN_SECOND = GPU_SECOND + 2 * CPU_CORE_SECOND + 8 * GI_B_SECOND
CONTROLLER_SECOND = CPU_CORE_SECOND + 2 * GI_B_SECOND
PREP_SECOND = CPU_CORE_SECOND + 4 * GI_B_SECOND
BOOT_ALLOWANCE = 120
SAVE_ALLOWANCE = 360
BATCH_TIMEOUT = 2 * (TRAIN_TIMEOUT + BOOT_ALLOWANCE) + 600
FOLLOWUP_TIMEOUT = BATCH_TIMEOUT + TRAIN_TIMEOUT + 900
OVERNIGHT_TIMEOUT = (
    BATCH_TIMEOUT + 6 * (CPU_PREP_TIMEOUT + BOOT_ALLOWANCE) + 3 * (SMOKE_TIMEOUT + BOOT_ALLOWANCE)
)
app = modal.App("nlp-formal-sft-4058")
inputs = modal.Volume.from_name("nlp-4058-input", create_if_missing=True)
outputs = modal.Volume.from_name("nlp-4058-output", create_if_missing=True)
locks = modal.Dict.from_name("nlp-4058-job-locks", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .pip_install_from_requirements(ROOT / "config/requirements/sft-4058-linux.lock.txt")
    .add_local_file(ROOT / "src/training/formal_sft_4058.py", "/workspace/formal_sft_4058.py")
    .add_local_file(ROOT / "src/training/sft_4058_resume.py", "/workspace/sft_4058_resume.py")
    .add_local_file(ROOT / "config/training/4058/llama_modelscope_mirror.json", str(LLAMA_MIRROR))
    .add_local_file(ROOT / "config/training/4058/cpu_sampler_validation.json", str(SAMPLER_REPORT))
    .add_local_dir(ROOT / "formal/release/v0.1/train_4058", str(RELEASE))
)
prep_env = {
    "SFT_LLAMA_SOURCE": os.environ.get("SFT_LLAMA_SOURCE", "huggingface"),
    "SFT_USE_HF_SECRET": os.environ.get("SFT_USE_HF_SECRET", "0"),
}
prep_secrets = (
    [modal.Secret.from_name("nlp-huggingface", required_keys=["HF_TOKEN"])]
    if prep_env["SFT_USE_HF_SECRET"] == "1"
    else []
)
mounts = {INPUT: inputs.with_mount_options(read_only=True), OUTPUT: outputs}
offline = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
controller = {
    "image": image,
    "volumes": mounts,
    "cpu": 0.5,
    "memory": 2048,
    "max_containers": 1,
    "retries": 0,
    "scaledown_window": 2,
}
gpu_worker = {
    "image": image,
    "gpu": "A100-40GB",
    "volumes": mounts,
    "env": offline,
    "cpu": 2.0,
    "memory": 8192,
    "min_containers": 0,
    "buffer_containers": 0,
    "scaledown_window": 2,
    "startup_timeout": BOOT_ALLOWANCE,
    "retries": 0,
    "max_containers": 2,
    "single_use_containers": True,
}


def pipeline():
    sys.path.insert(0, "/workspace")
    import formal_sft_4058

    return formal_sft_4058


def check_preparation(sft, model):
    snapshot, cache = sft.workspace_paths(INPUT, model)
    prepared = sft.preflight(RELEASE, model, snapshot, cache)
    if sft.read_json(cache / "modal_ready.json") != prepared:
        raise ValueError(f"Run the separate CPU validation for {model} again")
    return prepared


def check_budget(credits: float) -> float:
    if not math.isfinite(credits) or not 0 < credits <= 30:
        raise ValueError("Pass the verified remaining free credit balance (0 < USD <= 30)")
    return credits * 0.9


def acquire_controller_lock():
    call = modal.current_function_call_id()
    if not locks.put("gpu-controller", call, skip_if_exists=True):
        raise RuntimeError("Another SFT scheduler is active or needs reconciliation")
    return call


@app.function(
    image=image,
    volumes={INPUT: inputs},
    secrets=prep_secrets,
    env=prep_env,
    timeout=CPU_PREP_TIMEOUT,
    startup_timeout=BOOT_ALLOWANCE,
    memory=4096,
    cpu=1.0,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def prepare(model: str = "qwen"):
    sft = pipeline()
    mirror = LLAMA_MIRROR if os.environ.get("SFT_LLAMA_SOURCE") == "modelscope" else None
    result = sft.prepare(RELEASE, INPUT, model, llama_mirror=mirror)
    inputs.commit()
    print(json.dumps(result, indent=2))


@app.function(
    image=image,
    volumes={INPUT: inputs},
    env=offline,
    timeout=CPU_PREP_TIMEOUT,
    startup_timeout=BOOT_ALLOWANCE,
    memory=4096,
    cpu=1.0,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def validate(model: str = "qwen"):
    sft = pipeline()
    import accelerate
    import datasets
    import peft
    import torch
    import transformers

    snapshot, cache = sft.workspace_paths(INPUT, model)
    result = sft.preflight(RELEASE, model, snapshot, cache)
    for name, spec in result["weights"].items():
        if sft.file_digest(snapshot / name) != spec["sha256"]:
            raise ValueError(f"Cached weight hash mismatch: {name}")
    for condition in sft.CONDITIONS:
        sft.read_cached_rows(cache, condition, result)
    sft.write_json(cache / "modal_ready.json", result)
    inputs.commit()
    print(
        json.dumps(
            {
                "model": model,
                "validation": "passed",
                "torch_cuda": torch.version.cuda,
                "versions": [
                    accelerate.__version__,
                    datasets.__version__,
                    peft.__version__,
                    transformers.__version__,
                ],
            },
            indent=2,
        )
    )


@app.function(**gpu_worker, timeout=SMOKE_TIMEOUT)
def _smoke_worker(job: dict):
    started = time.monotonic()
    sft = pipeline()
    result = sft.gpu_run(
        RELEASE,
        INPUT,
        OUTPUT,
        job["model"],
        "neutral",
        42,
        job["micro_batch"],
        True,
        False,
        outputs.commit,
        git_commit=job["git_commit"],
    )
    result["gpu_function_seconds"] = time.monotonic() - started
    result["estimated_cost_usd"] = result["gpu_function_seconds"] * GPU_RUN_SECOND
    sft.write_json(OUTPUT / "smoke" / job["model"] / f"batch-{job['micro_batch']}.json", result)
    outputs.commit()
    return result


@app.function(**controller, timeout=SMOKE_TIMEOUT + BOOT_ALLOWANCE + 90)
def smoke(model: str, credits: float, micro_batch: int = 1, git_commit: str = ""):
    """Submit one smoke check after independent CPU validation and a fresh balance check."""
    if check_budget(credits) < (SMOKE_TIMEOUT + BOOT_ALLOWANCE) * (
        GPU_RUN_SECOND + CONTROLLER_SECOND
    ):
        raise RuntimeError("Free credits do not cover even the bounded GPU smoke check")
    sft = pipeline()
    acquire_controller_lock()
    try:
        for family in sft.MODELS:
            check_preparation(sft, family)
        print(
            json.dumps(
                _smoke_worker.remote(
                    {"model": model, "micro_batch": micro_batch, "git_commit": git_commit},
                ),
                indent=2,
            )
        )
    finally:
        locks.pop("gpu-controller", None)


@app.function(**gpu_worker, timeout=TRAIN_TIMEOUT)
def _train_worker(job: dict):
    started = time.monotonic()
    if expected_gpu := job.get("expected_gpu"):
        import torch

        actual_gpu = torch.cuda.get_device_name(0)
        if actual_gpu != expected_gpu:
            raise RuntimeError(f"Expected {expected_gpu}, got {actual_gpu}")
    sft = pipeline()
    out = OUTPUT / "runs" / job["model"] / job["condition"] / f"seed-{job['seed']}"
    deadline = started + job["limit_seconds"] - SAVE_ALLOWANCE
    result = train_job(sft, out, job, deadline)
    result["gpu_function_seconds"] = time.monotonic() - started
    result["estimated_cost_usd"] = result["gpu_function_seconds"] * GPU_RUN_SECOND
    run_report = out / ("interrupted.json" if result.get("status") else "run_summary.json")
    sft.write_json(run_report, result)
    outputs.commit()
    return {"status": result.get("status", "completed"), "seconds": result["gpu_function_seconds"]}


def train_job(sft, out, job, deadline):
    from sft_4058_resume import configure_verified_resume, resume_source_sha256

    model, condition, seed = (job[key] for key in ("model", "condition", "seed"))
    restore = None
    if job["resume"]:
        restore = configure_verified_resume(
            sft, RELEASE, INPUT, out, model, condition, seed, SAMPLER_REPORT
        )
    try:
        result = sft.gpu_run(
            RELEASE, INPUT, OUTPUT, model, condition, seed, job["micro_batch"], False,
            job["resume"], outputs.commit, deadline, git_commit=job["git_commit"],
        )
    finally:
        if restore is not None:
            restore()
    if job["resume"]:
        result["resume_source_sha256"] = resume_source_sha256(sft)
    return result


@app.function(**gpu_worker, timeout=TRAIN_TIMEOUT)
def _single_train_worker(model: str, condition: str, seed: int, limit_seconds: int, git_commit: str):
    """Train exactly one condition without a remote scheduler that can replay submissions."""
    started = time.monotonic()
    sft = pipeline()
    import torch

    if model not in sft.MODELS or condition not in sft.CONDITIONS or seed not in sft.SEEDS:
        raise ValueError("Unknown formal training condition")
    expected = "NVIDIA A100-SXM4-40GB"
    gpu = torch.cuda.get_device_name(0)
    if gpu != expected:
        raise RuntimeError(f"Expected {expected}, got {gpu}")
    call_id = modal.current_function_call_id()
    key = f"train:{model}:{condition}:{seed}"
    if not locks.put(key, call_id, skip_if_exists=True) and locks.get(key) != call_id:
        raise RuntimeError(f"An existing training call owns {key}")
    budget_key = f"deadline:{call_id}"
    locks.put(budget_key, time.time() + limit_seconds - SAVE_ALLOWANCE, skip_if_exists=True)
    try:
        remaining = locks[budget_key] - time.time()
        if remaining < BOOT_ALLOWANCE:
            raise RuntimeError("The original admission has too little time to train and save safely")
        out = OUTPUT / "runs" / model / condition / f"seed-{seed}"
        if (out / "run_summary.json").is_file():
            return sft.verify_final_adapter(out)
        resume = any(sft.checkpoint_complete(p) for p in out.glob("checkpoint-*"))
        job = {"model": model, "condition": condition, "seed": seed, "resume": resume,
               "micro_batch": FORMAL_MICRO_BATCH, "git_commit": git_commit}
        print(json.dumps({**job, "gpu": gpu, "limit_seconds": limit_seconds,
                          "call_id": call_id}), flush=True)
        result = train_job(sft, out, job, time.monotonic() + remaining)
        result["gpu_function_seconds"] = time.monotonic() - started
        result["estimated_cost_usd"] = result["gpu_function_seconds"] * GPU_RUN_SECOND
        name = "interrupted.json" if result.get("status") else "run_summary.json"
        sft.write_json(out / name, result)
        outputs.commit()
        return {"status": result.get("status", "completed"), "steps": result["global_steps"]}
    finally:
        locks.pop(key, None)


@app.local_entrypoint()
def single_train(model: str, condition: str, seed: int, limit_seconds: int, git_commit: str):
    if not valid_worker_limit(limit_seconds):
        raise ValueError("Choose a timeout that leaves time for model loading, training and saving")
    print(_single_train_worker.with_options(timeout=limit_seconds).remote(
        model, condition, seed, limit_seconds, git_commit,
    ))


def matching_call_inputs(graph, call_id):
    for item in graph:
        if item.function_call_id == call_id:
            yield item
        yield from matching_call_inputs(item.children, call_id)


def valid_worker_limit(seconds):
    return type(seconds) is int and BOOT_ALLOWANCE + SAVE_ALLOWANCE < seconds <= TRAIN_TIMEOUT


@app.function(**controller, timeout=OVERNIGHT_TIMEOUT)
def _continue_detached_batch(manifest: dict):
    """Fill the two slots as existing single-run calls finish."""
    sft = pipeline()
    from modal.types import InputStatus

    seed, prior, jobs = (manifest[key] for key in ("seed", "prior", "jobs"))
    jobs = list(jobs)
    pairs = [(row["model"], row["condition"]) for row in [*prior, *jobs]]
    if (
        seed not in sft.SEEDS or not 0 < len(prior) <= 2 or not jobs
        or len(pairs) != len(set(pairs))
        or any(model not in sft.MODELS or condition not in sft.CONDITIONS for model, condition in pairs)
        or any(not valid_worker_limit(job["limit_seconds"]) for job in jobs)
        or any("resume_limit_seconds" in row and not valid_worker_limit(row["resume_limit_seconds"])
               for row in [*prior, *jobs])
    ):
        raise ValueError("Invalid detached batch manifest")

    active = [(run, modal.FunctionCall.from_id(run["call_id"]), False) for run in prior]
    owner = acquire_controller_lock()
    models = {model for model, _ in pairs}
    failures = []
    try:
        for model in sorted(models):
            check_preparation(sft, model)
        print(json.dumps({"status": "watching", "controller_call": owner, "seed": seed,
                          "prior": prior, "queued": jobs}), flush=True)
        while active or (jobs and not failures):
            for run, call, launched_here in active[:]:
                model, condition = run["model"], run["condition"]
                try:
                    inputs = list(matching_call_inputs(call.get_call_graph(), call.object_id))
                except Exception as exc:
                    print(f"Could not observe {call.object_id}: {exc!r}", flush=True)
                    continue
                if not inputs or any(item.status == InputStatus.PENDING for item in inputs):
                    continue
                path = OUTPUT / "runs" / model / condition / f"seed-{seed}"
                outputs.reload()
                if (launched_here and len(inputs) == 1 and inputs[0].status == InputStatus.FAILURE
                        and not run.get("hardware_retry") and not path.exists()):
                    jobs.insert(0, {**run, "hardware_retry": True})
                    active.remove((run, call, launched_here))
                    continue
                try:
                    if len(inputs) != 1 or inputs[0].status != InputStatus.SUCCESS:
                        raise RuntimeError(f"Modal terminal state: {[item.status.name for item in inputs]}")
                    pause_file = path / "interrupted.json"
                    if pause_file.is_file() and not (path / "run_summary.json").is_file():
                        pause = sft.read_json(pause_file)
                        checkpoint = path / f"checkpoint-{pause['global_steps']}"
                        if (pause["status"] != "checkpointed_before_timeout"
                                or pause["resume_checkpoint"] != checkpoint.name
                                or not sft.checkpoint_complete(checkpoint)):
                            raise RuntimeError(f"Unverified terminal checkpoint: {checkpoint}")
                        print(json.dumps({"status": "checkpointed", "seed": seed, "model": model,
                                          "condition": condition, "call_id": call.object_id,
                                          "steps": pause["global_steps"]}), flush=True)
                        if resume_limit := run.get("resume_limit_seconds"):
                            jobs.insert(0, {"model": model, "condition": condition,
                                            "limit_seconds": resume_limit, "resuming": True})
                        active.remove((run, call, launched_here))
                        continue
                    summary = sft.verify_final_adapter(path)
                    print(json.dumps({"status": "saved", "seed": seed, "model": model,
                                      "condition": condition, "call_id": call.object_id,
                                      "steps": summary["global_steps"]}), flush=True)
                    if all((path.parent.parent / c / path.name / "run_summary.json").is_file()
                           for c in sft.CONDITIONS):
                        print(json.dumps(sft.verify_matched_group(OUTPUT, model, seed)), flush=True)
                except Exception as exc:
                    failures.append(f"{model}/{condition}: {exc!r}")
                active.remove((run, call, launched_here))
            while jobs and len(active) < 2 and not failures:
                job = jobs.pop(0)
                model, condition = job["model"], job["condition"]
                outputs.reload()
                path = OUTPUT / "runs" / model / condition / f"seed-{seed}"
                if (path / "run_summary.json").is_file():
                    sft.verify_final_adapter(path)
                    continue
                marker = (f"batch-submit:{owner}:{model}:{condition}:"
                          f"{int(bool(job.get('resuming')))}:{int(bool(job.get('hardware_retry')))}")
                if not locks.put(marker, True, skip_if_exists=True):
                    raise RuntimeError(f"A previous submission needs reconciliation for {model}/{condition}")
                limit = job["limit_seconds"]
                call = _single_train_worker.with_options(timeout=limit).spawn(
                    model, condition, seed, limit, manifest["git_commit"],
                )
                active.append((job, call, True))
                print(json.dumps({"status": "submitted", "seed": seed, "model": model,
                                  "condition": condition, "call_id": call.object_id}), flush=True)
            if active:
                time.sleep(20)
        if failures:
            raise RuntimeError(f"Batch stopped after remaining workers settled: {failures}")
    finally:
        locks.pop("gpu-controller", None)


@app.local_entrypoint()
def continue_batch(manifest_path: str):
    manifest = json.loads(Path(manifest_path).read_text())
    print(_continue_detached_batch.remote(manifest))


@app.function(**controller, timeout=300)
def archive_unfinished_attempts(items: list[dict]):
    """Archive failed runs that have no complete checkpoint before retrying."""
    from datetime import datetime, timezone
    from modal.types import InputStatus

    sft = pipeline()
    outputs.reload()
    archived = []
    for item in items:
        model, condition, seed = item['model'], item['condition'], item['seed']
        if model not in sft.MODELS or condition not in sft.CONDITIONS or seed not in sft.SEEDS:
            raise ValueError('Unknown formal training condition')
        lock = f'train:{model}:{condition}:{seed}'
        call_id = item.get('call_id')
        lock_owner = locks.get(lock)
        if call_id is not None:
            graph = modal.FunctionCall.from_id(call_id).get_call_graph()
            matches = list(matching_call_inputs(graph, call_id))
            if len(matches) != 1 or matches[0].status not in (InputStatus.FAILURE, InputStatus.TERMINATED, InputStatus.TIMEOUT):
                raise RuntimeError(f'Call {call_id} is not confirmed failed')
        if lock_owner is not None and lock_owner != call_id:
            raise RuntimeError(f'The lock for {model}/{condition}/{seed} belongs to a different call')
        source = OUTPUT / 'runs' / model / condition / f'seed-{seed}'
        if not source.exists() or (source / 'run_summary.json').is_file():
            continue
        if any(sft.checkpoint_complete(path) for path in source.glob('checkpoint-*')):
            raise RuntimeError(f'An incomplete attempt has a usable checkpoint: {source}')
        state = source / 'task_state.json'
        if not state.is_file():
            raise RuntimeError(f'Cannot classify unfinished attempt: {source}')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        target = OUTPUT / 'archived-attempts' / model / condition / f'seed-{seed}-{stamp}'
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        source.rename(target)
        archived.append({'source': str(source), 'target': str(target)})
    outputs.commit()
    for item in items:
        if item.get('call_id') is None:
            continue
        lock = f"train:{item['model']}:{item['condition']}:{item['seed']}"
        if locks.get(lock) == item['call_id']:
            locks.pop(lock, None)
    print(json.dumps({'archived': archived}), flush=True)


@app.local_entrypoint()
def archive_failed(items_json: str):
    print(archive_unfinished_attempts.remote(json.loads(Path(items_json).read_text())))


def batch_cap(jobs, worker_timeout=TRAIN_TIMEOUT):
    return (worker_timeout + BOOT_ALLOWANCE) * (
        jobs * GPU_RUN_SECOND + math.ceil(jobs / 2) * CONTROLLER_SECOND
    )


@app.function(**controller, timeout=BATCH_TIMEOUT)
def batch(
    model: str,
    credits: float,
    seed: int = 42,
    micro_batch: int = 1,
    git_commit: str = "",
    conditions: str = "all",
):
    """Run one condition, the rewrite pair, or all three conditions."""
    choices = {
        "all": ("neutral", "empathy", "original"),
        "rewrites": ("neutral", "empathy"),
        "original": ("original",),
        "reduced": ("neutral",),
        "enhanced": ("empathy",),
    }
    if conditions not in choices:
        raise ValueError(f"Use --conditions {' / '.join(choices)}")
    owner = acquire_controller_lock()
    try:
        run_batch(
            model, check_budget(credits), seed, micro_batch, git_commit, owner, choices[conditions]
        )
    finally:
        locks.pop("gpu-controller", None)


def run_batch(
    model,
    spendable,
    seed,
    micro_batch,
    git_commit,
    owner,
    conditions=("neutral", "empathy", "original"),
):
    jobs = build_jobs(model, seed, micro_batch, git_commit, conditions)
    run_jobs(jobs, spendable, owner)
    sft = pipeline()
    outputs.reload()
    if set(conditions) == set(sft.CONDITIONS):
        print(json.dumps(sft.verify_matched_group(OUTPUT, model, seed), indent=2))
        return
    summaries = [
        sft.verify_final_adapter(OUTPUT / "runs" / model / c / f"seed-{seed}") for c in conditions
    ]
    orders = {tuple(summary["sample_order_sha256_by_epoch"]) for summary in summaries}
    if len(orders) != 1:
        raise RuntimeError("Selected conditions sampled data in a different order")
    print(json.dumps({
        "model": model,
        "seed": seed,
        "conditions": conditions,
        "sample_order_sha256_by_epoch": list(orders.pop()),
    }, indent=2))


def build_jobs(model, seed, micro_batch, git_commit, conditions):
    sft = pipeline()
    if model not in sft.MODELS or seed not in sft.SEEDS:
        raise ValueError("Unknown model or seed")
    if micro_batch != FORMAL_MICRO_BATCH:
        raise ValueError(f"Formal training uses the validated micro batch {FORMAL_MICRO_BATCH}")
    prepared = check_preparation(sft, model)
    for family in sft.MODELS:
        report = sft.read_json(OUTPUT / "smoke" / family / f"batch-{micro_batch}.json")
        if not report.get("checkpoint_resume_verified") or not report.get("gpu_function_seconds"):
            raise RuntimeError(f"The full GPU smoke check is missing for {family}")
        if any(report["prepared"][k] != v for k, v in sft.preparation_key(RELEASE, family).items()):
            raise RuntimeError(f"The GPU smoke check is stale for {family}")
    smoke_report = sft.read_json(OUTPUT / "smoke" / model / f"batch-{micro_batch}.json")
    if smoke_report["prepared"] != prepared:
        raise RuntimeError("The selected model's smoke check predates CPU preparation")
    # Use the slower of the short sample-based and token-based projections, plus headroom.
    limit = math.ceil(
        (
            max(
                sft.ROWS * sft.EPOCHS / smoke_report["samples_per_second"],
                max(c["total_tokens"] for c in prepared["conditions"].values())
                * sft.EPOCHS
                / smoke_report["tokens_per_second"],
            )
            * 1.25
        )
        + smoke_report["model_load_seconds"]
        + SAVE_ALLOWANCE
    )
    jobs = []
    for condition in conditions:
        out = OUTPUT / "runs" / model / condition / f"seed-{seed}"
        if (out / "run_summary.json").is_file():
            sft.verify_final_adapter(out)
            continue
        resume = any(sft.checkpoint_complete(p) for p in out.glob("checkpoint-*"))
        if out.exists() and not resume:
            raise RuntimeError(f"Inspect the interrupted attempt at {out} before relaunching")
        jobs.append(
            {
                "model": model,
                "condition": condition,
                "seed": seed,
                "micro_batch": micro_batch,
                "resume": resume,
                "limit_seconds": limit,
                "git_commit": git_commit,
            }
        )
    return jobs


def job_waves(jobs):
    waves = [jobs[index : index + 2] for index in range(0, len(jobs), 2)]
    duration = sum(max(job["limit_seconds"] for job in wave) + BOOT_ALLOWANCE for wave in waves) + 600
    cap = sum((job["limit_seconds"] + BOOT_ALLOWANCE) * GPU_RUN_SECOND for job in jobs)
    cap += duration * CONTROLLER_SECOND
    return waves, duration, cap


def run_jobs(jobs, spendable, owner):
    # Include setup, shutdown and a controller allowance in the batch cap.
    waves, duration, cap = job_waves(jobs)
    if cap > spendable:
        raise RuntimeError(
            f"The selected conditions require ${cap:.2f} reserved; ${spendable:.2f} is available"
        )
    if duration > BATCH_TIMEOUT:
        raise RuntimeError("Estimated duration exceeds the controller timeout")
    print(
        json.dumps(
            {
                "jobs": jobs,
                "reserved_upper_estimate_usd": cap,
                "controller_call": owner,
            },
            indent=2,
        )
    )
    for wave in waves:
        pending = []
        failed = []
        try:
            for job in wave:
                worker = _train_worker.with_options(timeout=job["limit_seconds"])
                pending.append((job, worker.spawn(job)))
        except Exception as exc:
            failed.append(str(exc))
        for job, call in pending:
            try:
                result = call.get()
                print(json.dumps({"job": job, "call_id": call.object_id, "result": result}))
                if result["status"] != "completed":
                    failed.append(f"{job['condition']}: {result['status']}")
            except Exception as exc:
                failed.append(f"{job['condition']}: {exc}")
        if failed:
            raise RuntimeError(f"Batch stopped after current jobs settled: {failed}")


@app.function(**controller, timeout=BATCH_TIMEOUT)
def seed42_second_round(credits: float, git_commit: str, with_llama: bool = True):
    """Finish Qwen Original with the optional parallel Llama Reduced run."""
    owner = acquire_controller_lock()
    try:
        sft = pipeline()
        qwen = OUTPUT / "runs" / "qwen"
        configs = []
        for condition in ("neutral", "empathy"):
            run = qwen / condition / "seed-42"
            sft.verify_final_adapter(run)
            configs.append(sft.read_json(run / "run_config.json"))
        keys = (
            "gpu", "python", "software", "cuda", "revision", "arguments", "lora",
            "code_sha256", "release_sha256",
        )
        if any(configs[0][key] != configs[1][key] for key in keys):
            raise RuntimeError("Prior Qwen runs do not have matching configurations")
        jobs = build_jobs("qwen", 42, FORMAL_MICRO_BATCH, git_commit, ("original",))
        if with_llama:
            interrupted = OUTPUT / "runs" / "llama" / "neutral" / "seed-42"
            if interrupted.exists() and not (interrupted / "run_summary.json").exists():
                report = sft.read_json(interrupted / "task_state.json")
                if (
                    report["status"] == "interrupted"
                    and not report["checkpoint_available"]
                    and not any(interrupted.glob("checkpoint-*"))
                ):
                    archive = OUTPUT / "archived-attempts" / "llama" / "neutral" / report["app_id"]
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    if archive.exists():
                        raise FileExistsError(archive)
                    interrupted.rename(archive)
                    outputs.commit()
            jobs += build_jobs("llama", 42, FORMAL_MICRO_BATCH, git_commit, ("neutral",))
        for job in jobs:
            job["expected_gpu"] = configs[0]["gpu"]
        run_jobs(jobs, check_budget(credits), owner)
        outputs.reload()
        print(json.dumps(sft.verify_matched_group(OUTPUT, "qwen", 42), indent=2))
    finally:
        locks.pop("gpu-controller", None)


@app.function(**controller, timeout=FOLLOWUP_TIMEOUT)
def seed42_llama_followup(previous_call: str, round_cap: float, git_commit: str):
    """Wait for the detached Qwen/Llama batch and admit one finite Llama batch."""
    if not math.isfinite(round_cap) or not 0 < round_cap <= 21:
        raise ValueError("Pass the verified cap for this entire round (0 < USD <= 21)")
    if locks.get("gpu-controller") != previous_call:
        raise RuntimeError("The specified first batch is not the current GPU controller")
    print(json.dumps({"status": "waiting_for_first_batch", "round_cap_usd": round_cap}))
    modal.FunctionCall.from_id(previous_call).get(timeout=BATCH_TIMEOUT)

    owner = acquire_controller_lock()
    try:
        sft = pipeline()
        outputs.reload()
        print(json.dumps(sft.verify_matched_group(OUTPUT, "qwen", 42), indent=2))
        llama = OUTPUT / "runs" / "llama"
        prior_runs = (OUTPUT / "runs" / "qwen" / "original" / "seed-42", llama / "neutral" / "seed-42")
        # Reserve both controllers' full time and extra worker startup/finalization.
        reserved = (BATCH_TIMEOUT + FOLLOWUP_TIMEOUT) * CONTROLLER_SECOND
        for path in prior_runs:
            summary = sft.verify_final_adapter(path)
            seconds = summary["gpu_function_seconds"]
            if not math.isfinite(seconds) or seconds <= 0:
                raise RuntimeError(f"Invalid worker time in {path}")
            reserved += (seconds + BOOT_ALLOWANCE + 60) * GPU_RUN_SECOND
            for step in range(127, sft.EPOCHS * sft.STEPS_PER_EPOCH + 1, 127):
                checkpoint = path / f"checkpoint-{step}"
                if sft.read_json(checkpoint / "complete.json")["step"] != step or not all(
                    (checkpoint / name).stat().st_size > 0
                    for name in sft.CHECKPOINT_FILES if name != "optimizer.pt"
                ):
                    raise RuntimeError(f"Checkpoint {step} is incomplete in {path}")

        remaining = round_cap - reserved
        if remaining <= 0:
            print(json.dumps({"status": "budget_stop", "reserved_usd": reserved}))
            return
        interrupted = llama / "empathy" / "seed-42"
        if interrupted.exists() and not (interrupted / "run_summary.json").exists():
            state_file = interrupted / "task_state.json"
            report = sft.read_json(state_file)
            if (
                report["status"] == "interrupted"
                and report["checkpoint_available"] is False
                and not any(interrupted.glob("checkpoint-*"))
            ):
                archive = OUTPUT / "archived-attempts" / "llama" / "empathy" / report["app_id"]
                archive.parent.mkdir(parents=True, exist_ok=True)
                if archive.exists():
                    raise FileExistsError(archive)
                interrupted.rename(archive)
                outputs.commit()
        jobs = build_jobs("llama", 42, FORMAL_MICRO_BATCH, git_commit, ("empathy", "original"))
        expected_gpu = sft.read_json(llama / "neutral" / "seed-42" / "run_config.json")["gpu"]
        for job in jobs:
            job["expected_gpu"] = expected_gpu
        while jobs and job_waves(jobs)[2] > remaining:
            jobs.pop()
        print(json.dumps({"remaining_batch_budget_usd": remaining, "admitted_jobs": len(jobs)}))
        if not jobs:
            return
        run_jobs(jobs, remaining, owner)
        outputs.reload()
        if (llama / "original" / "seed-42" / "run_summary.json").is_file():
            print(json.dumps(sft.verify_matched_group(OUTPUT, "llama", 42), indent=2))
    finally:
        locks.pop("gpu-controller", None)


@app.function(**controller, timeout=OVERNIGHT_TIMEOUT)
def overnight(credits: float, model: str = "qwen", micro_batch: int = 1, git_commit: str = ""):
    """Prepare, smoke-test, and finish one matched seed-42 group after detaching."""
    sft = pipeline()
    if model not in sft.MODELS:
        raise ValueError("Unknown model")
    if micro_batch != FORMAL_MICRO_BATCH:
        raise ValueError(f"Formal training uses the validated micro batch {FORMAL_MICRO_BATCH}")
    spendable = check_budget(credits)
    owner = acquire_controller_lock()
    try:
        # Resolve the gated model first, before spending time downloading public model weights.
        families = ("llama", "qwen", "mistral")
        prepared = {}
        for family in families:
            try:
                prepared[family] = check_preparation(sft, family)
            except (OSError, ValueError):
                pass
        smoke_needed = []
        for family in families:
            path = OUTPUT / "smoke" / family / f"batch-{micro_batch}.json"
            report = sft.read_json(path) if path.is_file() else {}
            if (
                family not in prepared
                or report.get("prepared") != prepared[family]
                or not report.get("checkpoint_resume_verified")
                or not report.get("gpu_function_seconds")
            ):
                smoke_needed.append(family)
        jobs = 0
        for condition in sft.CONDITIONS:
            out = OUTPUT / "runs" / model / condition / "seed-42"
            if (out / "run_summary.json").is_file():
                sft.verify_final_adapter(out)
            elif not out.exists() or any(
                sft.checkpoint_complete(p) for p in out.glob("checkpoint-*")
            ):
                jobs += 1
            else:
                raise RuntimeError(f"Inspect the interrupted attempt at {out} before relaunching")
        if jobs == 0:
            print(json.dumps(sft.verify_matched_group(OUTPUT, model, 42), indent=2))
            return
        cpu_cap = (
            2
            * (len(families) - len(prepared))
            * (CPU_PREP_TIMEOUT + BOOT_ALLOWANCE)
            * (PREP_SECOND + CONTROLLER_SECOND)
        )
        smoke_cap = (
            len(smoke_needed)
            * (SMOKE_TIMEOUT + BOOT_ALLOWANCE)
            * (GPU_RUN_SECOND + CONTROLLER_SECOND)
        )
        pipeline_cap = cpu_cap + smoke_cap + batch_cap(jobs) + 600 * CONTROLLER_SECOND
        if pipeline_cap > spendable:
            raise RuntimeError(
                f"Overnight run requires ${pipeline_cap:.2f} reserved; ${spendable:.2f} is available"
            )
        print(json.dumps({"reserved_upper_estimate_usd": pipeline_cap, "controller_call": owner}))
        for family in families:
            if family not in prepared:
                prepare.remote(family)
                validate.remote(family)
        inputs.reload()
        for family in families:
            check_preparation(sft, family)
        for family in smoke_needed:
            _smoke_worker.remote(
                {"model": family, "micro_batch": micro_batch, "git_commit": git_commit}
            )
        outputs.reload()
        run_batch(model, spendable - cpu_cap - smoke_cap, 42, micro_batch, git_commit, owner)
    finally:
        locks.pop("gpu-controller", None)


@app.function(**controller)
def status():
    sft = pipeline()
    tasks = sft.task_manifest(OUTPUT)
    owner = locks.get("gpu-controller")
    if owner is None:
        for task in tasks:
            if task["status"] in {"running", "resumed"}:
                task["status"] = "interrupted"
    print(json.dumps({"controller_call": owner, "tasks": tasks}, indent=2))
