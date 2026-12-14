"""Amended blind scoring: fixed Sonnet subset, full Gemma; no condition mapping."""

from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
from src.evaluation.judge_slides_eval import (
    CONFIG,
    RUBRIC_SHA,
    confirm_batch,
    credential,
    load_rows,
    load_rubric,
    render_prompt,
    rule,
    run,
    safe_model,
    sha,
    validate,
    verify_full,
)


def ids_sha(ids):
    return sha("\n".join(sorted(ids)).encode())


def selection(main, manifest):
    """Recompute and verify the fixed sample on the original blinded export."""
    cfg = json.loads(CONFIG.read_text())
    if sha(main.read_bytes()) != cfg["main_sha256"]:
        raise ValueError("Original main.csv hash mismatch")
    rows = load_rows(main)
    verify_full(rows, "main")
    manifest_bytes = manifest.read_bytes()
    if sha(manifest_bytes) != cfg["sampling_manifest_sha256"]:
        raise ValueError("Supply the original frozen v1.1 manifest; its bytes do not match")
    m = json.loads(manifest_bytes)
    groups = defaultdict(set)
    for row in rows:
        groups[row["dataset"]].add(row["pair_id"])
    quotas = cfg["quota_by_dataset"]
    if set(groups) != set(quotas):
        raise ValueError("Unexpected dataset strata")
    chosen = set()
    for dataset, pairs in groups.items():

        def rank(pair):
            return (sha(f"{cfg['sampling_seed']}\0{dataset}\0{pair}".encode()), pair)

        if len(pairs) < quotas[dataset]:
            raise ValueError("Insufficient source pairs")
        chosen.update((dataset, p) for p in sorted(pairs, key=rank)[: quotas[dataset]])
    primary = {r["response_id"] for r in rows if (r["dataset"], r["pair_id"]) in chosen}
    human = set(m["human_validation_ids"])
    all_ids = {r["response_id"] for r in rows}
    sonnet = primary | human
    remainder = all_ids - sonnet
    if (
        human - all_ids
        or set(m["primary_ids"]) != primary
        or set(m["validation_only_ids"]) != human - primary
    ):
        raise ValueError("Manifest does not match frozen sample")
    for name, ids in [
        ("primary", primary),
        ("human", human),
        ("sonnet", sonnet),
        ("remainder", remainder),
    ]:
        if len(ids) != cfg[name + "_n"] or ids_sha(ids) != cfg[name + "_ids_sha256"]:
            raise ValueError(f"Frozen {name} ID count or hash mismatch")
    by_code = defaultdict(set)
    for r in rows:
        if r["response_id"] in primary:
            by_code[r["model_code"]].add(r["item_id"])
    if (
        len(by_code) != 30
        or any(len(items) != 240 for items in by_code.values())
        or len({frozenset(v) for v in by_code.values()}) != 1
    ):
        raise ValueError("Unbalanced primary item coverage")
    return rows, primary, human, sonnet, remainder


def verify_run_ids(config, scores, expected):
    if config["selected_ids_sha256"] != ids_sha(expected) or set(scores) != expected:
        raise ValueError("Run is missing rows, has extra rows, or has a different selection hash")


def load_candidate(path, candidate, source_rows, expected):
    """Authenticate the frozen run identity and validate each completed score offline."""
    settings = json.loads(CONFIG.read_text())
    profile = settings["judges"][candidate]
    conf = json.loads((path / "judge_config.json").read_text())
    sections, template = rubric = load_rubric()
    required = {
        "mode": "full",
        "dataset": "main",
        "blind_input_sha256": settings["main_sha256"],
        "rubric_sha256": RUBRIC_SHA,
        "template_sha256": sha(template.encode()),
        "section_sha256": {k: sha(v.encode()) for k, v in sections.items()},
    }
    same_profile = {k: v for k, v in conf["judge"].items() if k != "role"} == {
        k: v for k, v in profile.items() if k != "role"
    }
    if not same_profile or any(conf.get(k) != v for k, v in required.items()):
        raise ValueError(f"{candidate} run configuration does not match the frozen settings")
    source = {row["response_id"]: row for row in source_rows}
    scores = {}
    for file in sorted((path / "rows").glob("*.json")):
        row = json.loads(file.read_text())
        rid = row.get("response_id")
        if rid not in expected or rid in scores or file.stem != rid:
            raise ValueError(f"{candidate}: unexpected or duplicate response ID")
        orig = source[rid]
        if (
            row.get("status") != "complete"
            or row.get("task") != orig["task"]
            or row.get("input_sha256") != sha(render_prompt(orig, rubric).encode())
        ):
            raise ValueError(f"{candidate}: unfinished score or mismatched input on {rid}")
        score = validate(orig["task"], row["score"], orig["response"], int(orig["truncated"]))
        exact = rule(orig)
        method = row.get("method")
        if exact is not None:
            if method != "rule" or score != exact or row.get("actual_model") is not None:
                raise ValueError(f"{candidate}: incorrect deterministic score on {rid}")
        elif method != "llm" or row.get("actual_model") != profile["model"]:
            raise ValueError(f"{candidate}: unexpected scoring method or returned model on {rid}")
        scores[rid] = {**score, "response_id": rid, "task": orig["task"], "_method": method}
    verify_run_ids(conf, scores, expected)
    return conf, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("main", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--scope", choices=("check", "sample", "remainder"), default="check")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--confirm-spend", action="store_true")
    p.add_argument(
        "--first-batch",
        action="store_true",
        help="Process only the first 20 API rows in the resumable run",
    )
    p.add_argument(
        "--sample-csv", type=Path, help="Optionally verify the existing 7,320-row handoff CSV"
    )
    p.add_argument(
        "--verify-sonnet-runs",
        nargs=2,
        type=Path,
        metavar=("SAMPLE_RUN", "REMAINDER_RUN"),
        help="Offline check of the optional disjoint Sonnet continuation",
    )
    args = p.parse_args()
    rows, primary, human, sonnet, remainder = selection(args.main, args.manifest)
    rubric = load_rubric()
    if args.sample_csv:
        expected = {r["response_id"]: r for r in rows if r["response_id"] in sonnet}
        if {r["response_id"]: r for r in load_rows(args.sample_csv)} != expected:
            p.error("Personal Sonnet CSV differs from the original manifest selection")
    if args.scope == "check":
        if args.verify_sonnet_runs:
            a, b = args.verify_sonnet_runs
            if a.resolve() == b.resolve():
                p.error("The continuation must be stored separately")
            _, sample_scores = load_candidate(a, "sonnet", rows, sonnet)
            _, remaining_scores = load_candidate(b, "sonnet", rows, remainder)
            if sample_scores.keys() & remaining_scores.keys() or len(sample_scores) + len(
                remaining_scores
            ) != len(rows):
                p.error("Sonnet runs do not partition the frozen core")
            print(
                json.dumps(
                    {
                        "supplemental_sonnet_verified": len(rows),
                        "sample": len(sample_scores),
                        "remainder": len(remaining_scores),
                        "primary_scope_unchanged": True,
                    }
                )
            )
            return 0
        print(
            json.dumps(
                dict(
                    primary=len(primary),
                    human=len(human),
                    human_extra=len(human - primary),
                    sonnet=len(sonnet),
                    remainder=len(remainder),
                    sonnet_api_rows=sum(
                        rule(r) is None for r in rows if r["response_id"] in sonnet
                    ),
                )
            )
        )
        return 0
    if args.verify_sonnet_runs:
        p.error("--verify-sonnet-runs requires the offline check scope")
    if not args.confirm_spend or not args.out or args.workers < 1:
        p.error(
            "A positive worker count, output directory and explicit --confirm-spend are required"
        )
    cfg = json.loads(CONFIG.read_text())
    profile = cfg["judges"]["sonnet"]
    safe_model(profile["model"])
    wanted = sonnet if args.scope == "sample" else remainder
    subset = [r for r in rows if r["response_id"] in wanted]
    try:
        confirm_batch(args.out, args.first_batch, profile["model"], args.main, subset)
    except ValueError as error:
        p.error(str(error))
    key = credential(profile["key_env"])
    if not key:
        p.error("Configure the authorized ANTHROPIC_API_KEY first")
    return run(
        subset,
        rubric,
        args.out,
        profile,
        key,
        "full",
        "main",
        args.main,
        args.workers,
        first_batch=args.first_batch,
    )


if __name__ == "__main__":
    raise SystemExit(main())
