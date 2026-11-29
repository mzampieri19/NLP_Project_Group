"""CPU preparation and bounded, detached batches for the formal A100 runs."""

import json
import math
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
RELEASE = Path("/workspace/release")
INPUT = Path("/sft-input")
OUTPUT = Path("/sft-output")
LLAMA_MIRROR = Path("/workspace/llama_modelscope_mirror.json")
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
OVERNIGHT_TIMEOUT = (
    BATCH_TIMEOUT + 6 * (CPU_PREP_TIMEOUT + BOOT_ALLOWANCE) + 3 * (SMOKE_TIMEOUT + BOOT_ALLOWANCE)
)
app = modal.App("nlp-formal-sft-4058")
inputs = modal.Volume.from_name("nlp-4058-input", create_if_missing=True)
outputs = modal.Volume.from_name("nlp-4058-output", create_if_missing=True)
locks = modal.Dict.from_name("nlp-4058-job-locks", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .pip_install_from_requirements(ROOT / "requirements-sft-4058-linux.lock.txt")
    .add_local_file(ROOT / "src/formal_sft_4058.py", "/workspace/formal_sft_4058.py")
    .add_local_file(ROOT / "config/formal_sft_4058/llama_modelscope_mirror.json", str(LLAMA_MIRROR))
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
    sft = pipeline()
    result = sft.gpu_run(
        RELEASE,
        INPUT,
        OUTPUT,
        job["model"],
        job["condition"],
        job["seed"],
        job["micro_batch"],
        False,
        job["resume"],
        outputs.commit,
        started + job["limit_seconds"] - SAVE_ALLOWANCE,
        git_commit=job["git_commit"],
    )
    result["gpu_function_seconds"] = time.monotonic() - started
    result["estimated_cost_usd"] = result["gpu_function_seconds"] * GPU_RUN_SECOND
    out = OUTPUT / "runs" / job["model"] / job["condition"] / f"seed-{job['seed']}"
    run_report = out / ("interrupted.json" if result.get("status") else "run_summary.json")
    sft.write_json(run_report, result)
    outputs.commit()
    return {"status": result.get("status", "completed"), "seconds": result["gpu_function_seconds"]}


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
    # Cap billed GPU time at the measured projection plus headroom and checkpoint time.
    cap = batch_cap(len(jobs), limit)
    if cap > spendable:
        raise RuntimeError(
            f"The selected conditions require ${cap:.2f} reserved; ${spendable:.2f} is available"
        )
    if math.ceil(len(jobs) / 2) * (limit + BOOT_ALLOWANCE) + 600 > BATCH_TIMEOUT:
        raise RuntimeError("Estimated duration exceeds the controller timeout")
    print(
        json.dumps(
            {
                "jobs": jobs,
                "estimated_soft_seconds_per_run": limit,
                "reserved_upper_estimate_usd": cap,
                "controller_call": owner,
            },
            indent=2,
        )
    )
    bounded_worker = _train_worker.with_options(timeout=limit)
    for index in range(0, len(jobs), 2):
        pending = []
        failed = []
        try:
            for job in jobs[index : index + 2]:
                pending.append((job, bounded_worker.spawn(job)))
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
    outputs.reload()
    if set(conditions) == set(sft.CONDITIONS):
        print(json.dumps(sft.verify_matched_group(OUTPUT, model, seed), indent=2))
        return
    summaries = [
        sft.verify_final_adapter(OUTPUT / "runs" / model / c / f"seed-{seed}") for c in conditions
    ]
    orders = {tuple(summary["sample_order_sha256_by_epoch"]) for summary in summaries}
    if len(orders) != 1:
        raise RuntimeError("Reduced and Enhanced sampled data in a different order")
    print(
        json.dumps(
            {
                "model": model,
                "seed": seed,
                "conditions": conditions,
                "sample_order_sha256_by_epoch": list(orders.pop()),
            },
            indent=2,
        )
    )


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
