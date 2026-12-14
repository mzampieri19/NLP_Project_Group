"""Mirror committed Modal training artifacts and logs to local storage."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import modal
from modal.exception import NotFoundError
from modal.volume import FileEntryType

from src.training.formal_sft_4058 import (
    EPOCHS,
    ROWS,
    STEPS_PER_EPOCH,
    digest,
    file_digest,
    read_json,
    verify_final_adapter,
)


def write_atomic(path, data):
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_bytes(data)
    pending.replace(path)


def mirror_runs(volume, prefix, destination, previous):
    try:
        entries = {
            entry.path: entry for entry in volume.iterdir(prefix) if entry.type == FileEntryType.FILE
        }
    except FileNotFoundError:
        # A worker can exit before it creates an output directory.
        return
    except NotFoundError as exc:
        if str(exc) != "No such file or directory":
            raise
        return
    complete = {Path(name).parent for name in entries if name.endswith("/complete.json")}
    # A local completion marker should be visible only after its checkpoint files.
    for name in sorted(entries, key=lambda name: (name.endswith("/complete.json"), name)):
        entry = entries[name]
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unexpected volume path {name}")
        checkpoint = next((p for p in relative.parents if p.name.startswith("checkpoint-")), None)
        if checkpoint and checkpoint not in complete:
            continue
        target = destination / relative
        metadata = [entry.size, entry.mtime]
        if (
            previous.get(name) == metadata
            and target.is_file()
            and target.stat().st_size == entry.size
        ):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix(target.suffix + ".partial")
        try:
            with pending.open("wb") as output:
                volume.read_file_into_fileobj("/" + name, output)
            if pending.stat().st_size != entry.size:
                raise RuntimeError(f"Volume file changed during download: {name}")
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
        previous[name] = metadata
        print(f"Synced {name} ({entry.size} bytes)", flush=True)


def verify_backups(destination, prefix, seed, conditions):
    summaries = {}
    checkpoint_interval = STEPS_PER_EPOCH // 2
    checkpoint_steps = range(checkpoint_interval, STEPS_PER_EPOCH * EPOCHS + 1, checkpoint_interval)
    checkpoint_files = ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "sample_order.json")
    repo = Path(__file__).resolve().parents[2]
    _, model, *_ = prefix.strip("/").split("/")
    sampler = read_json(repo / "config/training/4058/cpu_sampler_validation.json")
    expected_order = sampler["models"][model][str(seed)]["sample_order_sha256_by_epoch"]
    checkpoint_hashes = {}
    for condition in conditions:
        run = destination / "runs" / model / condition / f"seed-{seed}"
        summary = verify_final_adapter(run)
        order = read_json(run / "sample_order.json")
        if len(order) != ROWS * EPOCHS:
            raise RuntimeError(f"Incorrect sample order size: {run}")
        order_hashes = [digest("\n".join(order[i:i + ROWS]).encode()) for i in range(0, len(order), ROWS)]
        if order_hashes != summary["sample_order_sha256_by_epoch"] or order_hashes != expected_order:
            raise RuntimeError(f"Sample order failed integrity checks: {run}")
        losses = [entry["loss"] for entry in summary["loss_curve"] if "loss" in entry]
        if not losses or not all(
            math.isfinite(loss) for loss in [*losses, summary["metrics"]["train_loss"]]
        ):
            raise RuntimeError(f"Loss failed integrity checks: {run}")
        config = read_json(run / "run_config.json")
        if (
            config["code_sha256"] != sampler["training_script_sha256"]
            or config["release_sha256"] != file_digest(repo / "formal/release/v0.1/train_4058/MANIFEST.json")
        ):
            raise RuntimeError(f"Source and release hashes failed integrity checks: {run}")
        checkpoint_hashes[condition] = {}
        for step in checkpoint_steps:
            checkpoint = run / f"checkpoint-{step}"
            marker = read_json(checkpoint / "complete.json")
            if marker["step"] != step or not all(
                (checkpoint / name).stat().st_size > 0 for name in checkpoint_files
            ):
                raise RuntimeError(f"Checkpoint backup is incomplete: {checkpoint}")
            checkpoint_order = read_json(checkpoint / "sample_order.json")
            if (
                read_json(checkpoint / "trainer_state.json")["global_step"] != step
                or marker["samples_seen"] != len(checkpoint_order)
                or checkpoint_order != order[: len(checkpoint_order)]
            ):
                raise RuntimeError(f"Checkpoint sampling or trainer progress differs: {checkpoint}")
            checkpoint_hashes[condition][step] = {
                **marker,
                "adapter_sha256": file_digest(checkpoint / "adapter_model.safetensors"),
            }
        summaries[condition] = summary
    if len({tuple(summary["sample_order_sha256_by_epoch"]) for summary in summaries.values()}) != 1:
        raise RuntimeError("The backed up runs have different sample orders")
    keys = ("epoch", "global_steps", "samples_seen", "adapter_sha256", "sample_order_sha256_by_epoch")
    return {
        condition: {**{key: summary[key] for key in keys}, "checkpoints": checkpoint_hashes[condition]}
        for condition, summary in summaries.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--prefix", default="/runs/qwen")
    parser.add_argument("--interval", default=60, type=int)
    parser.add_argument("--seed", type=int, default=42)
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument("--verify-conditions", nargs="+", choices=("original", "neutral", "empathy"))
    verification.add_argument("--verify-completed", action="store_true")
    args = parser.parse_args()
    if args.interval < 15:
        parser.error("Use a sync interval of at least 15 seconds")
    args.destination.mkdir(parents=True, exist_ok=True)
    state_file = args.destination / "sync_state.json"
    state = json.loads(state_file.read_text()) if state_file.is_file() else {}
    cli = Path(sys.executable).with_name("modal")
    volume = modal.Volume.from_name("nlp-4058-output", environment_name="main")
    while True:
        try:
            apps = json.loads(
                subprocess.check_output([cli, "app", "list", "--env", "main", "--json"], timeout=30)
            )
            app = next((item for item in apps if item["app_id"] == args.app), None)
            if app is None:
                raise RuntimeError(f"App {args.app} is not visible")
            scope = args.prefix.rstrip("/") + "/"
            mirror_runs(volume, scope, args.destination, state)
            write_atomic(state_file, (json.dumps(state, indent=2) + "\n").encode())
            logs = subprocess.check_output(
                [cli, "app", "logs", args.app, "--env", "main", "--timestamps", "--tail", "12000"],
                timeout=30,
            )
            write_atomic(args.destination / f"{args.app}.log", logs)
        except Exception as exc:
            print(f"Sync will retry: {exc}", file=sys.stderr, flush=True)
        else:
            if app["state"] == "stopped":
                print(f"Finished syncing stopped app {args.app}", flush=True)
                conditions = args.verify_conditions
                if args.verify_completed:
                    model = args.prefix.strip("/").split("/")[1]
                    root = args.destination / "runs" / model
                    conditions = [condition for condition in ("original", "neutral", "empathy")
                                  if (root / condition / f"seed-{args.seed}" / "run_summary.json").is_file()]
                if conditions:
                    try:
                        runs = verify_backups(
                            args.destination, args.prefix, args.seed, conditions
                        )
                        result = {"verified": True, "runs": runs}
                    except (OSError, ValueError, KeyError, RuntimeError) as exc:
                        result = {"verified": False, "error": str(exc)}
                    write_atomic(
                        args.destination / "backup_verification.json",
                        (json.dumps(result, indent=2) + "\n").encode(),
                    )
                    print(json.dumps(result), flush=True)
                    if not result["verified"]:
                        raise SystemExit(1)
                return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
