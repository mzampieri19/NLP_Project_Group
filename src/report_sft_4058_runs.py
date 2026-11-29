"""Report status, checkpoints and recorded GPU time for the 27 formal runs."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from formal_sft_4058 import checkpoint_complete, read_json, task_manifest, verify_final_adapter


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
            relative = final.relative_to(root).as_posix()
            completed_at = remote_files.get(relative, [None, final.stat().st_mtime])[1]
            task["completed_at_utc"] = datetime.fromtimestamp(completed_at, timezone.utc).isoformat()
        elif interrupted.is_file():
            summary = read_json(interrupted)
        else:
            continue
        if "gpu_function_seconds" in summary:
            task["recorded_gpu_hours_last_attempt"] = summary["gpu_function_seconds"] / 3600
        task["recorded_training_hours_last_attempt"] = summary["runtime_this_attempt_seconds"] / 3600
        for key in ("global_steps", "samples_seen", "peak_allocated_gib", "peak_reserved_gib"):
            task[key] = summary[key]
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/formal-4058"))
    args = parser.parse_args()
    print(json.dumps(build_report(args.root), indent=2))


if __name__ == "__main__":
    main()
