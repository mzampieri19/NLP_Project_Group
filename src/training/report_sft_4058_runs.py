"""Report status, checkpoints and recorded GPU time for the 27 formal runs."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.training.formal_sft_4058 import (
    checkpoint_complete,
    file_digest,
    read_json,
    task_manifest,
    verify_final_adapter,
)


def build_report(root: Path) -> list[dict]:
    sync_state = root / "sync_state.json"
    remote_files = read_json(sync_state) if sync_state.is_file() else {}
    tasks = task_manifest(root)
    for task in tasks:
        run = Path(task["output"])
        checkpoints = sorted(
            (path for path in run.glob("checkpoint-*") if (path / "complete.json").is_file()),
            key=lambda path: int(path.name.rsplit("-", 1)[1]),
        )
        resumable = [path for path in checkpoints if checkpoint_complete(path)]
        task["checkpoints"] = [str(path) for path in checkpoints]
        task["latest_resumable_checkpoint"] = str(resumable[-1]) if resumable else None
        task["completed_at_utc"] = None
        task["recorded_gpu_hours_last_attempt"] = None
        task["recorded_training_hours_last_attempt"] = None
        final = run / "run_summary.json"
        interrupted = run / "interrupted.json"
        if final.is_file():
            summary = verify_final_adapter(run)
            task["final_adapter_sha256"] = summary["adapter_sha256"]
            task["sample_order_sha256_by_epoch"] = summary["sample_order_sha256_by_epoch"]
            task["checkpoint_adapters"] = [
                {
                    **read_json(path / "complete.json"),
                    "adapter_sha256": file_digest(path / "adapter_model.safetensors"),
                }
                for path in checkpoints
            ]
            relative = final.relative_to(root).as_posix()
            completed_at = remote_files.get(relative, [None, final.stat().st_mtime])[1]
            task["completed_at_utc"] = datetime.fromtimestamp(completed_at, timezone.utc).isoformat()
        elif interrupted.is_file():
            summary = read_json(interrupted)
        else:
            continue
        if "gpu_function_seconds" in summary:
            task["recorded_gpu_hours_last_attempt"] = summary["gpu_function_seconds"] / 3600
        if "estimated_cost_usd" in summary:
            task["estimated_cost_usd_last_attempt"] = summary["estimated_cost_usd"]
        task["recorded_training_hours_last_attempt"] = summary["runtime_this_attempt_seconds"] / 3600
        for key in ("global_steps", "samples_seen", "peak_allocated_gib", "peak_reserved_gib"):
            task[key] = summary[key]
    return tasks


def combine_reports(roots: list[Path]) -> list[dict]:
    combined = {}
    for root in roots:
        for task in build_report(root):
            key = task["model"], task["condition"], task["seed"]
            prior = combined.get(key)
            if prior is not None and prior["status"] != "pending":
                if task["status"] != "pending":
                    raise ValueError(f"Found more than one local run for {key}")
                continue
            combined[key] = task
    return list(combined.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append")
    args = parser.parse_args()
    print(json.dumps(combine_reports(args.root or [Path("runs/formal-4058")]), indent=2))


if __name__ == "__main__":
    main()
