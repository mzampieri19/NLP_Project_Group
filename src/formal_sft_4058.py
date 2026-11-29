"""Frozen 4,058-example SFT: CPU verification/tokenization and single-GPU training."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import tempfile
import time
from importlib.metadata import version
from itertools import product
from pathlib import Path

MODELS = {
    "qwen": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "llama": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"),
}
CONDITIONS = ("original", "neutral", "empathy")
SEEDS = (42, 43, 44)
ROWS = 4058
MAX_LENGTH = 4096
EPOCHS = 3
EFFECTIVE_BATCH = 16
TEMPLATE_DATE = "26 Nov 2026"
STEPS_PER_EPOCH = math.ceil(ROWS / EFFECTIVE_BATCH)
CHECKPOINT_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "sample_order.json",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_release(release: Path) -> dict:
    manifest = read_json(release / "MANIFEST.json")
    sets = {}
    for condition in CONDITIONS:
        name = f"{condition}_sft_v0.1_4058.jsonl"
        raw = (release / (name + ".gz")).read_bytes()
        spec = manifest["files"][name]
        if digest(raw) != spec["sha256_gz"]:
            raise ValueError(f"Compressed SHA-256 mismatch: {name}")
        plain = gzip.decompress(raw)
        if digest(plain) != spec["sha256_uncompressed"]:
            raise ValueError(f"Uncompressed SHA-256 mismatch: {name}")
        sets[condition] = [json.loads(line) for line in plain.splitlines()]
        if len(sets[condition]) != ROWS:
            raise ValueError(f"Wrong row count: {name}")
    ids = set()
    for group in zip(*(sets[c] for c in CONDITIONS), strict=True):
        reference = group[0]
        identity = reference["id"]
        if identity in ids:
            raise ValueError(f"Duplicate ID: {identity}")
        ids.add(identity)
        for row in group:
            messages = row["messages"]
            if (
                row["id"] != identity
                or row["source_dataset"] != reference["source_dataset"]
                or messages[:-1] != reference["messages"][:-1]
                or len(messages) < 2
                or len(messages) % 2
                or any(
                    m["role"] != ("assistant" if i % 2 else "user") for i, m in enumerate(messages)
                )
                or not messages[-1]["content"].strip()
            ):
                raise ValueError(f"Invalid matched chat: {identity}")
    return sets


def encode(tokenizer, messages: list[dict]) -> tuple[list[int], int]:
    template_args = dict(tokenize=False, enable_thinking=False, date_string=TEMPLATE_DATE)
    prompt = tokenizer.apply_chat_template(
        messages[:-1], add_generation_prompt=True, **template_args
    )
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **template_args)
    if not full.startswith(prompt):
        raise ValueError(
            "Official template rendered a different history for training and inference"
        )
    reply = full[len(prompt) :].rstrip()
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    target = tokenizer.encode(reply, add_special_tokens=False)
    end = tokenizer.convert_ids_to_tokens(target[-1]) if target else None
    if end not in {"<|im_end|>", "<|eot_id|>", "</s>"}:
        raise ValueError("Missing assistant turn terminator")
    if any(i in tokenizer.all_special_ids for i in target[:-1]):
        raise ValueError("Unexpected special token in the supervised reply")
    decoded = tokenizer.decode(target, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if decoded.strip() != messages[-1]["content"].strip():
        raise ValueError("Supervised tokens do not decode to the final assistant reply")
    if len(prefix) + len(target) > MAX_LENGTH:
        raise ValueError(f"Sequence exceeds {MAX_LENGTH} tokens")
    # Compare IDs: a text prefix does not imply identical token boundaries.
    official = tokenizer.encode(full, add_special_tokens=False)
    if official[: len(prefix) + len(target)] != prefix + target:
        raise ValueError("Official full-template tokens differ at the assistant boundary")
    return prefix + target, len(prefix)


def preparation_key(release: Path, model: str) -> dict:
    return {
        "release_sha256": digest((release / "MANIFEST.json").read_bytes()),
        "code_sha256": digest(Path(__file__).read_bytes()),
        "model": MODELS[model][0],
        "revision": MODELS[model][1],
        "transformers": version("transformers"),
        "tokenizers": version("tokenizers"),
        "template_date": TEMPLATE_DATE,
    }


def prepare_tokens(release: Path, model: str, snapshot: Path, cache: Path) -> dict:
    from transformers import AutoTokenizer

    sets = load_release(release)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    cache.mkdir(parents=True, exist_ok=True)
    conditions = {}
    for condition, rows in sets.items():
        output = cache / f"{condition}.jsonl.gz"
        pending = cache / f"{condition}.tmp.gz"
        lengths = []
        max_id = None
        max_tokens = 0
        target_tokens = 0
        with gzip.open(pending, "wt", encoding="utf-8") as stream:
            for row in rows:
                try:
                    ids, start = encode(tokenizer, row["messages"])
                except ValueError as exc:
                    raise ValueError(f"{model}/{condition}/{row['id']}: {exc}") from exc
                stream.write(json.dumps({"id": row["id"], "input_ids": ids, "start": start}) + "\n")
                if len(ids) > max_tokens:
                    max_id, max_tokens = row["id"], len(ids)
                lengths.append(len(ids))
                target_tokens += len(ids) - start
        pending.replace(output)
        conditions[condition] = {
            "rows": len(rows),
            "max_tokens": max_tokens,
            "max_row_id": max_id,
            "total_tokens": sum(lengths),
            "supervised_tokens": target_tokens,
            "sha256": digest(output.read_bytes()),
        }
    report = {**preparation_key(release, model), "conditions": conditions}
    write_json(cache / "prepared.json", report)
    return report


def required_weight_files(snapshot: Path) -> set[str]:
    weight_index = snapshot / "model.safetensors.index.json"
    return (
        {"model.safetensors"}
        if not weight_index.exists()
        else set(read_json(weight_index)["weight_map"].values())
    )


def preflight(release: Path, model: str, snapshot: Path, cache: Path) -> dict:
    weights = required_weight_files(snapshot)
    verified = read_json(snapshot / "verified_weights.json")
    if verified["revision"] != MODELS[model][1] or not weights.issubset(verified["weights"]):
        raise ValueError(f"Unexpected model revision or shards: {snapshot}")
    verified_shards = {name: verified["weights"][name] for name in sorted(weights)}
    for name, spec in verified_shards.items():
        if (snapshot / name).stat().st_size != spec["size"]:
            raise ValueError(f"Weight size mismatch: {name}")
    report = read_json(cache / "prepared.json")
    if any(report[k] != value for k, value in preparation_key(release, model).items()):
        raise ValueError("CPU preparation is stale. Rerun prepare for this model.")
    return {**report, "weights": verified_shards}


def read_cached_rows(cache: Path, condition: str, report: dict) -> list[dict]:
    contents = (cache / f"{condition}.jsonl.gz").read_bytes()
    if digest(contents) != report["conditions"][condition]["sha256"]:
        raise ValueError(f"Token cache hash mismatch: {condition}")
    return [json.loads(line) for line in gzip.decompress(contents).splitlines()]


def collate_rows(batch, pad):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    tokens = [torch.tensor(row["input_ids"], dtype=torch.long) for row in batch]
    labels = [ids.clone() for ids in tokens]
    for row, label in zip(batch, labels, strict=True):
        label[: row["start"]] = -100
    return {
        "input_ids": pad_sequence(tokens, batch_first=True, padding_value=pad),
        "attention_mask": pad_sequence([torch.ones_like(ids) for ids in tokens], batch_first=True),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
        "row_indices": torch.tensor([row["index"] for row in batch]),
    }


def recorded_trainer_class():
    from torch.utils.data import SequentialSampler
    from transformers import Trainer

    class RecordedTrainer(Trainer):
        def __init__(self, *args, sample_order, ordered=False, **kwargs):
            super().__init__(*args, **kwargs)
            self.sample_order = sample_order
            self.ordered = ordered
            if not self.model_accepts_loss_kwargs:
                raise RuntimeError("Model must accept num_items_in_batch for token-normalized loss")

        def _get_train_sampler(self, train_dataset=None):
            if self.ordered:
                return SequentialSampler(
                    self.train_dataset if train_dataset is None else train_dataset
                )
            return super()._get_train_sampler(train_dataset)

        def training_step(self, model, inputs, num_items_in_batch=None):
            if num_items_in_batch is None:
                raise RuntimeError("Missing supervised-token count for the accumulated batch")
            self.sample_order.extend(
                self.train_dataset[i]["id"] for i in inputs.pop("row_indices").tolist()
            )
            return super().training_step(model, inputs, num_items_in_batch)

    return RecordedTrainer


def checkpoint_complete(folder: Path) -> bool:
    return (folder / "complete.json").is_file() and all(
        (folder / name).is_file() for name in CHECKPOINT_FILES
    )


def verify_final_adapter(out: Path) -> dict:
    summary = read_json(out / "run_summary.json")
    adapter = out / "final_adapter" / "adapter_model.safetensors"
    if (
        summary["epoch"] != EPOCHS
        or summary["global_steps"] != STEPS_PER_EPOCH * EPOCHS
        or summary["samples_seen"] != ROWS * EPOCHS
        or summary["adapter_sha256"] != file_digest(adapter)
        or not (adapter.parent / "adapter_config.json").is_file()
    ):
        raise RuntimeError(f"Epoch 3 adapter failed integrity checks: {out}")
    return summary


def verify_matched_group(root: Path, model: str, seed: int) -> dict:
    dirs = [root / "runs" / model / condition / f"seed-{seed}" for condition in CONDITIONS]
    summaries = [verify_final_adapter(out) for out in dirs]
    orders = {tuple(summary["sample_order_sha256_by_epoch"]) for summary in summaries}
    if len(orders) != 1:
        raise RuntimeError("The three conditions have different sample orders")
    configs = [read_json(out / "run_config.json") for out in dirs]
    for key in (
        "revision",
        "arguments",
        "lora",
        "software",
        "cuda",
        "gpu",
        "tf32",
        "attention_backend",
        "release_sha256",
        "code_sha256",
    ):
        if any(config[key] != configs[0][key] for config in configs[1:]):
            raise RuntimeError(f"Unmatched training configuration for {model}/{seed}: {key}")
    return {
        "model": model,
        "seed": seed,
        "conditions": CONDITIONS,
        "sample_order_sha256_by_epoch": list(orders.pop()),
    }


def gpu_driver() -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()


def train_adapter(
    snapshot: Path,
    rows: list[dict],
    out: Path,
    provenance: dict,
    seed: int,
    micro_batch: int,
    smoke: bool,
    resume: bool,
    persist,
    deadline: float | None = None,
    git_commit: str | None = None,
) -> dict:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU per training job is required")
    gpu = torch.cuda.get_device_properties(0)
    if (
        "A100" not in gpu.name
        or not 35 <= gpu.total_memory / 2**30 < 50
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(f"Expected a BF16-capable A100 40GB, found {gpu.name}")
    accumulation = EFFECTIVE_BATCH // micro_batch
    arguments = {
        "num_train_epochs": EPOCHS,
        "per_device_train_batch_size": micro_batch,
        "gradient_accumulation_steps": accumulation,
        "learning_rate": 1e-4,
        "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "optim": "adamw_torch",
        "bf16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "seed": seed,
        "data_seed": seed,
        "dataloader_drop_last": False,
        "group_by_length": False,
        "save_strategy": "steps",
        "save_steps": 1 if smoke else 127,
        "max_steps": len(rows) // EFFECTIVE_BATCH if smoke else -1,
        "report_to": "none",
        "logging_steps": 1 if smoke else 10,
        "logging_first_step": True,
        "remove_unused_columns": False,
        "accelerator_config": {"use_seedable_sampler": True},
    }
    lora = dict(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    config = {
        **provenance,
        "arguments": arguments,
        "lora": lora,
        "software": {
            p: version(p) for p in ("torch", "transformers", "peft", "accelerate", "tokenizers")
        },
        "gpu": gpu.name,
        "gpu_memory_gib": round(gpu.total_memory / 2**30, 3),
        "cuda": torch.version.cuda,
        "driver": gpu_driver(),
        "python": platform.python_version(),
        "tf32": False,
        "attention_backend": "sdpa",
    }
    git_commit = git_commit or os.environ.get("SFT_GIT_COMMIT")
    if not git_commit and (Path(__file__).resolve().parents[1] / ".git").exists():
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).resolve().parents[1]
        ).strip()
    config["git_commit"] = git_commit
    config_file = out / "run_config.json"
    checkpoint = None
    order = []
    if out.exists():
        if (out / "run_summary.json").exists():
            raise FileExistsError(f"Run already complete: {out}")
        previous = read_json(config_file)
        if not resume or any(
            previous.get(key) != value
            for key, value in config.items()
            if key not in {"driver", "git_commit"}
        ):
            raise ValueError("Run exists. Resume requires the same frozen configuration.")
        candidates = [p for p in out.glob("checkpoint-*") if checkpoint_complete(p)]
        if not candidates:
            raise ValueError("No complete checkpoint to resume. Use a new run name.")
        checkpoint = max(candidates, key=lambda p: int(p.name.split("-")[-1]))
        order = read_json(checkpoint / "sample_order.json")
    else:
        if resume:
            raise FileNotFoundError(f"No run to resume: {out}")
        out.mkdir(parents=True)
        write_json(config_file, config)
        persist()

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    save_times = []
    timings = {}

    class SaveProgress(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if smoke:
                control.should_save = state.global_step == 1
                if state.global_step == 1:
                    control.should_training_stop = True
            if deadline is not None and time.monotonic() >= deadline:
                control.should_save = True
                control.should_training_stop = True

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if smoke and not all(
                torch.isfinite(p.grad).all().item()
                for p in model.parameters()
                if p.grad is not None
            ):
                raise RuntimeError("Smoke update had non-finite gradients")

        def on_step_begin(self, args, state, control, **kwargs):
            if smoke:
                torch.cuda.synchronize()
                timings[state.global_step + 1] = time.perf_counter()

        def on_save(self, args, state, control, **kwargs):
            started_saving = time.perf_counter()
            folder = out / f"checkpoint-{state.global_step}"
            write_json(folder / "sample_order.json", order)
            for filename in CHECKPOINT_FILES:
                if not (folder / filename).is_file():
                    raise RuntimeError(f"Missing checkpoint file: {filename}")
            write_json(
                folder / "complete.json",
                {"step": state.global_step, "epoch": state.epoch, "samples_seen": len(order)},
            )
            persist()
            save_times.append(
                {
                    "step": state.global_step,
                    "epoch": state.epoch,
                    "commit_seconds": time.perf_counter() - started_saving,
                }
            )
            for older in out.glob("checkpoint-*"):
                if older != folder and checkpoint_complete(older):
                    (older / "optimizer.pt").unlink()

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None and "loss" in logs:
                if not math.isfinite(logs["loss"]) or not math.isfinite(logs.get("grad_norm", 0.0)):
                    raise RuntimeError("Training reported non-finite loss or gradient norm")
                if smoke:
                    torch.cuda.synchronize()
                    timings[state.global_step] = time.perf_counter() - timings[state.global_step]

    torch.cuda.reset_peak_memory_stats()
    loading = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_cache=False,
    )
    model = get_peft_model(model, LoraConfig(**lora))
    loading_seconds = time.perf_counter() - loading
    trainable, parameters = model.get_nb_trainable_parameters()
    for i, row in enumerate(rows):
        row["index"] = i
    trainer_class = recorded_trainer_class()

    def make_trainer():
        return trainer_class(
            model=model,
            args=TrainingArguments(output_dir=str(out), logging_nan_inf_filter=False, **arguments),
            train_dataset=rows,
            data_collator=lambda batch: collate_rows(batch, pad),
            processing_class=tokenizer,
            callbacks=[SaveProgress()],
            sample_order=order,
            ordered=smoke,
        )

    trainer = make_trainer()
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    if smoke:
        first = out / "checkpoint-1"
        if result.global_step != 1 or not checkpoint_complete(first):
            raise RuntimeError("Smoke did not persist the first optimizer step")
        del trainer
        trainer = make_trainer()
        result = trainer.train(resume_from_checkpoint=str(first))
        if order != [row["id"] for row in rows] or result.global_step != arguments["max_steps"]:
            raise RuntimeError("Smoke resume changed sample order or step count")
    runtime = time.perf_counter() - started
    if not math.isfinite(result.training_loss) or result.global_step < 1:
        raise RuntimeError("Training did not produce a finite optimizer update")
    summary = {
        "runtime_this_attempt_seconds": runtime,
        "global_steps": result.global_step,
        "model_load_seconds": loading_seconds,
        "trainable_parameters": trainable,
        "model_parameters": parameters,
        "epoch": trainer.state.epoch,
        "samples_seen": len(order),
        "checkpoint_commits": save_times,
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "metrics": result.metrics,
        "resumed_from": checkpoint.name if checkpoint else None,
        "loss_curve": trainer.state.log_history,
        "git_commit": git_commit,
        "driver": config["driver"],
    }
    if smoke:
        representative_seconds = sum(timings[step] for step in range(2, result.global_step + 1))
        representative_rows = rows[EFFECTIVE_BATCH:]
        summary.update(
            {
                "checkpoint_resume_verified": True,
                "step_seconds": timings,
                "samples_per_second": len(representative_rows) / representative_seconds,
                "tokens_per_second": sum(len(row["input_ids"]) for row in representative_rows)
                / representative_seconds,
            }
        )
        with tempfile.TemporaryDirectory() as folder:
            adapter = Path(folder) / "adapter"
            model.save_pretrained(adapter)
            base = model.unload()
            reloaded = PeftModel.from_pretrained(base, adapter)
            reloaded.eval()
            row = rows[0]
            prompt = torch.tensor([row["input_ids"][: row["start"]]], device="cuda")
            with torch.inference_mode():
                generated = reloaded.generate(
                    input_ids=prompt,
                    attention_mask=torch.ones_like(prompt),
                    do_sample=False,
                    max_new_tokens=8,
                    pad_token_id=pad,
                    use_cache=True,
                )
            if generated.shape[1] <= prompt.shape[1]:
                raise RuntimeError("Reloaded adapter did not generate tokens")
        return summary

    if result.global_step < STEPS_PER_EPOCH * EPOCHS:
        summary["status"] = "checkpointed_before_timeout"
        summary["resume_checkpoint"] = f"checkpoint-{result.global_step}"
        write_json(out / "interrupted.json", summary)
        persist()
        return summary

    expected_ids = sorted(row["id"] for row in rows)
    by_epoch = [order[i : i + len(rows)] for i in range(0, len(order), len(rows))]
    if (
        result.global_step != STEPS_PER_EPOCH * EPOCHS
        or trainer.state.epoch != EPOCHS
        or (len(by_epoch) != EPOCHS or any(sorted(epoch) != expected_ids for epoch in by_epoch))
    ):
        raise RuntimeError("Actual training order did not include every ID once per epoch")
    summary["sample_order_sha256_by_epoch"] = [
        digest("\n".join(epoch).encode()) for epoch in by_epoch
    ]
    trainer.save_model(str(out / "final_adapter"))
    adapter = out / "final_adapter" / "adapter_model.safetensors"
    if not adapter.is_file() or not (adapter.parent / "adapter_config.json").is_file():
        raise FileNotFoundError("Final adapter is incomplete")
    summary["adapter_sha256"] = file_digest(adapter)
    from safetensors import safe_open

    with safe_open(adapter, framework="pt", device="cpu") as saved:
        if not saved.keys():
            raise ValueError("Final adapter contains no tensors")
    write_json(out / "sample_order.json", order)
    write_json(out / "run_summary.json", summary)
    verify_final_adapter(out)
    persist()
    latest = out / f"checkpoint-{result.global_step}" / "optimizer.pt"
    if latest.is_file():
        latest.unlink()
        persist()
    return summary


def workspace_paths(root: Path, model: str) -> tuple[Path, Path]:
    return root / "models" / model / MODELS[model][1], root / "prepared" / model


def fetch_llama_mirror(snapshot: Path, manifest_path: Path) -> None:
    import requests

    manifest = read_json(manifest_path)
    if (
        manifest["upstream_revision"] != MODELS["llama"][1]
        or manifest["modelscope_repo"] != "LLM-Research/Meta-Llama-3.1-8B-Instruct"
    ):
        raise ValueError("The ModelScope mirror must match the frozen Llama revision")
    url = f"https://modelscope.cn/api/v1/models/{manifest['modelscope_repo']}/repo"
    snapshot.mkdir(parents=True, exist_ok=True)
    weights = {}
    for name, spec in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError(f"Invalid mirror filename: {name}")
        final = snapshot / name
        if not (
            final.is_file()
            and final.stat().st_size == spec["size"]
            and file_digest(final) == spec["sha256"]
        ):
            pending = final.with_suffix(final.suffix + ".download")
            print(f"Downloading verified mirror file {name}", flush=True)
            hashed = hashlib.sha256()
            size = 0
            with requests.get(
                url,
                params={"Revision": spec["modelscope_revision"], "FilePath": name},
                stream=True,
                timeout=(15, 90),
            ) as response:
                response.raise_for_status()
                with pending.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                        size += len(chunk)
                        if size > spec["size"]:
                            raise ValueError(f"Mirror file is too large: {name}")
                        stream.write(chunk)
                        hashed.update(chunk)
            if size != spec["size"] or hashed.hexdigest() != spec["sha256"]:
                raise ValueError(f"Mirror file failed size or SHA-256 verification: {name}")
            pending.replace(final)
        if name.endswith(".safetensors"):
            weights[name] = {"size": spec["size"], "sha256": spec["sha256"]}
    if not weights:
        raise ValueError("Missing verified Llama mirror weights")
    write_json(
        snapshot / "verified_weights.json", {"revision": MODELS["llama"][1], "weights": weights}
    )
    write_json(snapshot / "mirror_provenance.json", manifest)


def prepare(release: Path, root: Path, model: str, *, llama_mirror: Path | None = None) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    # Check the release before fetching multi-GB model files.
    load_release(release)
    snapshot, cache = workspace_paths(root, model)
    model_id, revision = MODELS[model]
    if model == "llama" and llama_mirror is not None:
        fetch_llama_mirror(snapshot, llama_mirror)
    else:
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            local_dir=snapshot,
            allow_patterns=["*.json", "model*.safetensors", "*.jinja", "*.model", "merges.txt"],
            ignore_patterns=["original/*"],
        )
    if not (snapshot / "verified_weights.json").exists():
        info = HfApi().model_info(model_id, revision=revision, files_metadata=True)
        if info.sha != revision:
            raise ValueError("Model revision does not match pinned commit")
        verified = {}
        required = required_weight_files(snapshot)
        for entry in info.siblings:
            if entry.rfilename not in required:
                continue
            local = snapshot / entry.rfilename
            if (
                entry.lfs is None
                or local.stat().st_size != entry.size
                or file_digest(local) != entry.lfs.sha256
            ):
                raise ValueError(f"Weight verification failed: {entry.rfilename}")
            verified[entry.rfilename] = {"size": entry.size, "sha256": entry.lfs.sha256}
        if not required or set(verified) != required:
            raise ValueError("The pinned revision is missing indexed Safetensors weights")
        write_json(snapshot / "verified_weights.json", {"revision": revision, "weights": verified})
    if (cache / "prepared.json").exists():
        try:
            report = preflight(release, model, snapshot, cache)
            for condition in CONDITIONS:
                read_cached_rows(cache, condition, report)
            return report
        except (ValueError, FileNotFoundError):
            pass
    return prepare_tokens(release, model, snapshot, cache)


def task_manifest(root: Path) -> list[dict]:
    tasks = []
    for seed, model, condition in product(SEEDS, MODELS, ("neutral", "empathy", "original")):
        path = root / "runs" / model / condition / f"seed-{seed}"
        state = path / "task_state.json"
        status = read_json(state)["status"] if state.is_file() else "pending"
        tasks.append(
            {
                "model": model,
                "model_id": MODELS[model][0],
                "revision": MODELS[model][1],
                "condition": condition,
                "seed": seed,
                "status": status,
                "output": str(path),
            }
        )
    return tasks


def gpu_run(
    release: Path,
    input_root: Path,
    output_root: Path,
    model: str,
    condition: str,
    seed: int,
    micro_batch: int,
    smoke: bool,
    resume: bool,
    persist,
    deadline: float | None = None,
    git_commit: str | None = None,
) -> dict:
    if micro_batch not in (1, 2, 4) or seed not in SEEDS or condition not in CONDITIONS:
        raise ValueError("Use micro batch 1/2/4, seed 42/43/44, and original/neutral/empathy")
    snapshot, cache = workspace_paths(input_root, model)
    report = preflight(release, model, snapshot, cache)
    smoke_report = output_root / "smoke" / model / f"batch-{micro_batch}.json"
    if smoke:
        condition_rows = [read_cached_rows(cache, c, report) for c in CONDITIONS]
        longest = [max(rows, key=lambda row: len(row["input_ids"])) for rows in condition_rows]
        all_rows = [row for rows in condition_rows for row in rows]
        worst_case = sorted(all_rows, key=lambda row: len(row["input_ids"]), reverse=True)
        # Use distinct record objects even if a longest row also falls into the sampled batch.
        rows = [dict(row) for row in longest + worst_case[: EFFECTIVE_BATCH - len(longest)]]
        rows.extend(dict(row) for row in random.Random(42).sample(all_rows, 2 * EFFECTIVE_BATCH))
        with tempfile.TemporaryDirectory() as tmp:
            summary = train_adapter(
                snapshot,
                rows,
                Path(tmp) / "smoke",
                report,
                seed,
                micro_batch,
                True,
                False,
                lambda: None,
                git_commit=git_commit,
            )
        smoke_report.parent.mkdir(parents=True, exist_ok=True)
        result = {"prepared": report, "micro_batch": micro_batch, **summary}
        write_json(smoke_report, result)
        persist()
        return result
    if not smoke_report.is_file() or read_json(smoke_report)["prepared"] != report:
        raise ValueError(f"Run the smoke test for {model} with micro batch {micro_batch} first")
    rows = read_cached_rows(cache, condition, report)
    out = output_root / "runs" / model / condition / f"seed-{seed}"
    if (
        (out / "run_summary.json").exists()
        or (out.exists() and not resume)
        or (resume and not out.exists())
    ):
        raise ValueError(f"Existing state does not allow this invocation: {out}")

    def set_status(status: str, **details):
        if out.exists():
            write_json(out / "task_state.json", {"status": status, **details})
            persist()

    def checkpoint_commit():
        if not (out / "task_state.json").exists():
            set_status("running")
        else:
            persist()

    if resume:
        set_status("resumed")
    try:
        result = train_adapter(
            snapshot,
            rows,
            out,
            {**report, "condition": condition},
            seed,
            micro_batch,
            False,
            resume,
            checkpoint_commit,
            deadline,
            git_commit,
        )
    except Exception as exc:
        set_status("failed", error_type=type(exc).__name__)
        raise
    set_status("interrupted" if result.get("status") else "completed")
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "verify",
            "prepare",
            "validate-cache",
            "manifest",
            "smoke",
            "train",
            "verify-group",
        ),
    )
    parser.add_argument("--release", type=Path, default=Path("formal/release/v0.1/train_4058"))
    parser.add_argument("--model", choices=MODELS, default="qwen")
    parser.add_argument("--root", type=Path, default=Path("runs/formal-4058"))
    parser.add_argument("--condition", choices=CONDITIONS, default="neutral")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--micro-batch", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--llama-mirror", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        result = {c: len(rows) for c, rows in load_release(args.release).items()}
    elif args.command == "prepare":
        result = prepare(args.release, args.root, args.model, llama_mirror=args.llama_mirror)
    elif args.command == "validate-cache":
        snapshot, cache = workspace_paths(args.root, args.model)
        result = preflight(args.release, args.model, snapshot, cache)
        for condition in CONDITIONS:
            read_cached_rows(cache, condition, result)
    elif args.command == "manifest":
        result = task_manifest(args.root)
    elif args.command == "verify-group":
        result = verify_matched_group(args.root, args.model, args.seed)
    else:
        result = gpu_run(
            args.release,
            args.root,
            args.root,
            args.model,
            args.condition,
            args.seed,
            args.micro_batch,
            args.command == "smoke",
            args.resume,
            lambda: None,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
