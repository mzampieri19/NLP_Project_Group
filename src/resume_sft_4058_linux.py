"""Resume a formal checkpoint on Linux with the same sample-order guard as Modal."""

import argparse
import fcntl
import json
import os
from pathlib import Path

from . import formal_sft_4058 as sft
from .sft_4058_resume import configure_verified_resume, resume_source_sha256

REPO = Path(__file__).resolve().parents[1]
SAMPLER_REPORT = REPO / "config/formal_sft_4058/cpu_sampler_validation.json"


def resume(root: Path, release: Path, model: str, condition: str, seed: int) -> dict:
    out = root / "runs" / model / condition / f"seed-{seed}"
    if (out / "run_summary.json").is_file():
        raise FileExistsError(f"Formal training is already complete: {out}")
    if not any(sft.checkpoint_complete(checkpoint) for checkpoint in out.glob("checkpoint-*")):
        raise FileNotFoundError(f"No complete checkpoint to resume: {out}")

    lock = root / "locks" / model / condition / f"seed-{seed}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A Linux resume already owns {out}") from exc
        restore = configure_verified_resume(sft, release, root, out, model, condition, seed, SAMPLER_REPORT)
        try:
            result = sft.gpu_run(release, root, root, model, condition, seed, 1, False, True, os.sync)
        finally:
            restore()
        result["resume_source_sha256"] = resume_source_sha256(sft)
        report = out / ("interrupted.json" if result.get("status") else "run_summary.json")
        sft.write_json(report, result)
        os.sync()
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=REPO / "formal/release/v0.1/train_4058")
    parser.add_argument("--model", choices=sft.MODELS, required=True)
    parser.add_argument("--condition", choices=sft.CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, choices=sft.SEEDS, required=True)
    args = parser.parse_args()
    print(json.dumps(resume(args.root.resolve(), args.release, args.model, args.condition, args.seed), indent=2))


if __name__ == "__main__":
    main()
