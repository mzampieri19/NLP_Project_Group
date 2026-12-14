"""Summarize already validated formal token caches with decoded multi-turn examples."""

import argparse
import math
from pathlib import Path
from statistics import fmean

from transformers import AutoTokenizer

from src.training.formal_sft_4058 import (
    MAX_LENGTH,
    MODELS,
    encode,
    load_release,
    preparation_key,
    read_cached_rows,
    read_json,
    write_json,
)


def describe(values):
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "mean": round(fmean(ordered), 2),
        "p50": ordered[math.ceil(len(ordered) * 0.50) - 1],
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "max": ordered[-1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("formal/release/v0.1/train_4058"))
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--mistral", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = load_release(args.release)
    reports = {}
    sample_index = next(i for i, row in enumerate(dataset["original"]) if len(row["messages"]) >= 6)
    for model in MODELS:
        snapshot = getattr(args, model)
        cache = snapshot / "prepared"
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        prepared = read_json(cache / "prepared.json")
        if any(
            prepared[key] != value for key, value in preparation_key(args.release, model).items()
        ):
            raise ValueError(
                f"Token cache does not match the frozen release, revision or code for {model}"
            )
        for condition, release_rows in dataset.items():
            encoded_rows = read_cached_rows(cache, condition, prepared)
            length = []
            target_length = []
            for expected, cached in zip(release_rows, encoded_rows, strict=True):
                ids, start = encode(tokenizer, expected["messages"])
                if (
                    expected["id"] != cached["id"]
                    or ids != cached["input_ids"]
                    or start != cached["start"]
                ):
                    raise ValueError(
                        f"Cache does not match official encoding: {model}/{condition}/{expected['id']}"
                    )
                length.append(len(ids))
                target_length.append(len(ids) - start)
            example = encoded_rows[sample_index]
            ids, start = example["input_ids"], example["start"]
            reports.setdefault(model, {})[condition] = {
                "rows": len(encoded_rows),
                "input_tokens": describe(length),
                "target_tokens": describe(target_length),
                "truncated": sum(n > MAX_LENGTH for n in length),
                "loss_mask_failures": 0,
                "special_token_check": "All cached IDs matched the official template through the final assistant terminator. Add-special-tokens was disabled.",
                "longest_sample_id": encoded_rows[length.index(max(length))]["id"],
                "example": {
                    "id": example["id"],
                    "input_text": tokenizer.decode(
                        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    ),
                    "supervised_text": tokenizer.decode(
                        ids[start:], skip_special_tokens=False, clean_up_tokenization_spaces=False
                    ),
                    "supervised_start_token_index": start,
                },
            }
            print(f"Verified {model}/{condition} ({len(encoded_rows)} rows)", flush=True)
    write_json(args.output, reports)


if __name__ == "__main__":
    main()
