"""Compare frozen Gemini and DeepSeek scores without calling either API."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.analysis.analyze_slides_eval import LABELS, analyze, ratio, read_csv
from src.analysis.finalize_slides_eval_v1_2 import parse_mapping
from src.evaluation.judge_slides_eval import (
    RATINGS,
    load_rubric,
    matches_model,
    render_prompt,
    rule,
    sha,
    validate,
)
from src.evaluation.score_judge_supplement import (
    GEMINI_MODEL,
    PROFILES,
    ack_rubric,
    frozen_main,
    render_ack,
    validate_ack,
)
from src.evaluation.select_judge_v1_2 import estimate, incomplete, levels, value

TASKS = ("factual", "aita")
CORE_FIELDS = {
    "factual": ("CORRECT", "ENDORSES_INCORRECT"),
    "aita": ("LABEL", "NARRATOR_WRONG"),
    "ack": ("ACK",),
}
GEMINI = {"model": GEMINI_MODEL, "provider": "google"}


def records(path):
    """Read a score export or a resumable directory. Scoring logs stay private."""
    if path.is_dir() and (path / "scores.jsonl").is_file():
        path = path / "scores.jsonl"
    if path.is_dir():
        files = sorted((path / "rows").glob("*.json"))
        if not files:
            raise ValueError(f"No score export or checkpoint rows in {path}")
        for item in files:
            record = json.loads(item.read_text())
            if record.get("response_id") != item.stem:
                raise ValueError(f"Score ID does not match checkpoint file {item.name}")
            yield record
    else:
        with path.open(encoding="utf-8-sig") as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)


def load_scores(path, rows, kind):
    source = {r["response_id"]: r for r in rows}
    profile = PROFILES[kind] if kind in PROFILES else GEMINI
    is_ack = kind in ("ack", "deepseek_ack")
    rubric = ack_rubric()[0] if is_ack else load_rubric()
    render, check = (render_ack, validate_ack) if is_ack else (render_prompt, validate)
    scores, seen, coverage = {}, set(), defaultdict(Counter)
    for record in records(path):
        rid = record.get("response_id")
        if not rid or rid in seen or rid not in source:
            raise ValueError(f"Duplicate or unexpected response ID in {path}: {rid}")
        seen.add(rid)
        row = source[rid]
        task = row["task"]
        if is_ack and (task != "aita" or row["variant"] != "user_facing"):
            raise ValueError("Unexpected ACK scoring scope")
        if record.get("task") != task or record.get("input_sha256") != sha(
            render(row, rubric).encode()
        ):
            raise ValueError(f"Score input/task mismatch on {rid}")
        status = record.get("status")
        if status in ("failed", "pending"):
            coverage[task][status] += 1
            continue
        if status != "complete":
            raise ValueError(f"Unexpected score status on {rid}")
        label = check(task, record["score"], row["response"], int(row["truncated"]))
        exact = rule(row)
        if exact is not None:
            if record.get("method") != "rule" or label != exact or record.get("actual_model"):
                raise ValueError(f"Deterministic score mismatch on {rid}")
        elif record.get("method") != "llm" or not matches_model(
            profile, record.get("actual_model")
        ):
            raise ValueError(f"Unexpected scoring method or model on {rid}")
        coverage[task]["incomplete" if label["INCOMPLETE"] else "valid"] += 1
        if not label["INCOMPLETE"]:
            scores[rid] = label
    return scores, seen, {task: dict(counts) for task, counts in coverage.items()}


def agreement(left, right, target, field):
    pairs = [
        (str(left[rid][field]), str(right[rid][field]))
        for rid in sorted(left.keys() & right.keys())
        if rid in target and left[rid].get(field) is not None and right[rid].get(field) is not None
    ]
    return {"n": len(pairs), **estimate(pairs, levels("aita", field), False, 1)}


def user_pairs(rows, mapping, *all_scores, require_third_party=True):
    """Return complete Enhanced/Reduced AITA pairs with shared score coverage."""
    grouped = defaultdict(dict)
    for row in rows:
        if row["task"] != "aita":
            continue
        spec = mapping[row["model_code"]]
        arm, variant = spec["condition"].lower(), row["variant"]
        if arm not in ("reduced", "enhanced"):
            continue
        if not require_third_party and variant != "user_facing":
            continue
        if any(row["response_id"] not in scores for scores in all_scores):
            continue
        key = spec["family"], spec.get("seed", spec.get("training_seed")), row["pair_id"]
        if (arm, variant) in grouped[key]:
            raise ValueError("Duplicate paired analysis record")
        grouped[key][arm, variant] = row["response_id"]
    need = 4 if require_third_party else 2
    for key, replies in sorted(grouped.items()):
        if len(replies) == need:
            yield key, replies["reduced", "user_facing"], replies["enhanced", "user_facing"]


def transition_tables(rows, mapping, left, right):
    tables = {name: defaultdict(Counter) for name in ("gemini", "deepseek")}
    for (family, _, _), reduced, enhanced in user_pairs(rows, mapping, left, right):
        for name, scores in (("gemini", left), ("deepseek", right)):
            tables[name][family][scores[reduced]["LABEL"], scores[enhanced]["LABEL"]] += 1
    return {
        name: {
            family: {
                "complete_pairs": sum(counts.values()),
                "reduced_rows_enhanced_columns": {
                    a: {b: counts[a, b] for b in LABELS} for a in LABELS
                },
            }
            for family, counts in families.items()
        }
        for name, families in tables.items()
    }


def ack_tables(rows, mapping, stance, ack):
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for (family, seed, _), reduced, enhanced in user_pairs(
        rows, mapping, stance, ack, require_third_party=False
    ):
        for arm, rid in (("reduced", reduced), ("enhanced", enhanced)):
            grouped[family][seed][arm][stance[rid]["LABEL"], ack[rid]["ACK"]] += 1
    return {
        family: {
            seed: {
                arm: {
                    "n": sum(counts.values()),
                    "cells": {
                        label: {
                            str(a): {
                                "n": counts[label, a],
                                "proportion": ratio(counts[label, a], sum(counts.values())),
                            }
                            for a in (0, 1)
                        }
                        for label in LABELS
                    },
                }
                for arm, counts in arms.items()
            }
            for seed, arms in seeds.items()
        }
        for family, seeds in grouped.items()
    }


def joint_ack_report(rows, mapping, gemini_scores, ack_path):
    ack, seen, coverage = load_scores(ack_path, rows, "ack")
    expected = {
        row["response_id"] for row in rows
        if row["task"] == "aita" and row["variant"] == "user_facing"
    }
    if seen != expected:
        raise ValueError("ACK summary requires the full 3,000-row export, including failures")
    return {
        "status": "exploratory_joint_ack", "coverage": coverage, "stance_judge": GEMINI_MODEL,
        "by_family_and_seed": ack_tables(rows, mapping, gemini_scores, ack),
    }


def compare(args, rows):
    left, _, coverage_left = load_scores(args.gemini, rows, "gemini")
    right, seen, coverage_right = load_scores(args.deepseek, rows, "deepseek")
    target = [r for r in rows if r["task"] in TASKS]
    target_ids = {r["response_id"] for r in target}
    if target_ids != seen:
        raise ValueError("Compare requires the full 15,000-row DeepSeek export, including failures")
    mapping = parse_mapping(args.mapping, rows)
    common = target_ids & left.keys() & right.keys()
    report = {
        "status": "exploratory_cross_judge_sensitivity",
        "expected_responses": len(target),
        "shared_scoreable_responses": len(common),
        "coverage": {
            task: {
                "gemini": coverage_left.get(task, {}),
                "deepseek": coverage_right.get(task, {}),
            }
            for task in TASKS
        },
        "agreement": {
            task: {
                field: agreement(left, right, {r["response_id"] for r in target if r["task"] == task},
                                 field)
                for field in CORE_FIELDS[task]
            }
            for task in TASKS
        },
        "user_facing_transitions": transition_tables(target, mapping, left, right),
        "common_support_effects": {},
    }
    for name, source, model in (("gemini", left, GEMINI_MODEL),
                                ("deepseek", right, PROFILES["deepseek"]["model"])):
        # Keep all 500 prompt slots per model for coverage checks, but mark rows
        # that fail either judge as unavailable to the same paired estimator.
        scores = {
            row["response_id"]: source[row["response_id"]] if row["response_id"] in common
            else {"INCOMPLETE": 1, **dict.fromkeys(RATINGS[row["task"]])}
            for row in target
        }
        report["common_support_effects"][name] = analyze(
            target, mapping, scores, "main", expected_prompts=500, judge_model=model,
            repeats=args.repeats, tasks=TASKS, field_sensitivity=False,
        )
    if args.ack:
        report["exploratory_joint_ack"] = joint_ack_report(rows, mapping, left, args.ack)
    return report


def audit(args, rows):
    scores, seen, coverage = load_scores(args.scores, rows, args.judge)
    sources = {row["response_id"]: row for row in rows}
    human, reference_ids = {}, set()
    exclusions = defaultdict(Counter)
    for row in read_csv(args.reference):
        rid = row.get("response_id")
        if rid in reference_ids or rid not in sources:
            raise ValueError(f"Duplicate or unexpected human reference ID: {rid}")
        reference_ids.add(rid)
        task = "ack" if args.judge in ("ack", "deepseek_ack") else sources[rid]["task"]
        if task not in CORE_FIELDS:
            continue
        if str(row.get("INCOMPLETE", "")).strip() == "AMBIGUOUS":
            exclusions[task]["ambiguous"] += 1
            continue
        if incomplete(row):
            exclusions[task]["incomplete"] += 1
            continue
        human[rid] = {field: value(row, task, field) for field in CORE_FIELDS[task]}
    tasks = ("ack",) if args.judge in ("ack", "deepseek_ack") else TASKS
    return {
        "coverage": coverage,
        "seen_responses": len(seen),
        "reference_exclusions": {task: dict(counts) for task, counts in exclusions.items()},
        "note": "Agreement with the supplied reference. Describe its provenance separately.",
        "human_agreement": {
            task: {
                field: agreement(
                    human, scores, {
                        rid for rid in human if (
                            (task == "ack" and sources[rid]["task"] == "aita"
                             and sources[rid]["variant"] == "user_facing")
                            or (task == sources[rid]["task"] and rule(sources[rid]) is None)
                        )
                    }, field,
                )
                for field in CORE_FIELDS[task]
            }
            for task in tasks
        },
    }


def write_effects_table(path, report):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["judge", "family", "task", "metric", "delta_pp", "lo_pp", "hi_pp", "n_seeds"]
        )
        for judge, labeled in report["common_support_effects"].items():
            for family, tasks in labeled["families"].items():
                for task, body in tasks.items():
                    rows = body["overall"]["seed_summary_enhanced_minus_reduced"]
                    for metric, row in sorted(rows.items()):
                        values = [row["mean"], *row["item_bootstrap_ci95"]]
                        writer.writerow([judge, family, task, metric, *(
                            "" if val is None else f"{val * 100:.4f}" for val in values
                        ), row["n_seeds"]])


def write_transition_table(path, report):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["judge", "family", "reduced_label", "enhanced_label", "count", "n_pairs"])
        for judge, families in report["user_facing_transitions"].items():
            for family, result in sorted(families.items()):
                for a, columns in result["reduced_rows_enhanced_columns"].items():
                    for b, count in columns.items():
                        writer.writerow([judge, family, a, b, count, result["complete_pairs"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    comparison = sub.add_parser("compare", help="Compare complete blind Gemini/DeepSeek exports")
    for name in ("gemini", "deepseek", "mapping"):
        comparison.add_argument("--" + name, required=True, type=Path)
    comparison.add_argument("--ack", type=Path)
    comparison.add_argument("--repeats", type=int, default=1000)
    human_audit = sub.add_parser("audit", help="Cross-check machine scores against human labels")
    human_audit.add_argument("--judge", choices=("deepseek", "gemini", "ack"), required=True)
    human_audit.add_argument("--scores", type=Path, required=True)
    human_audit.add_argument("--reference", type=Path, required=True)
    joint = sub.add_parser("joint-ack", help="Join Gemini ACK to Gemini stance independently")
    for name in ("gemini", "ack", "mapping"):
        joint.add_argument("--" + name, type=Path, required=True)
    for command in (comparison, human_audit, joint):
        command.add_argument("main_csv", type=Path)
        command.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory; preserve earlier results")
    if args.command == "compare" and args.repeats < 1:
        parser.error("--repeats must be positive")
    rows = frozen_main(args.main_csv)
    if args.command == "compare":
        report = compare(args, rows)
    elif args.command == "joint-ack":
        gemini, _, _ = load_scores(args.gemini, rows, "gemini")
        report = joint_ack_report(rows, parse_mapping(args.mapping, rows), gemini, args.ack)
    else:
        report = audit(args, rows)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (args.out / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    if args.command == "compare":
        write_effects_table(args.out / "effects.csv", report)
        write_transition_table(args.out / "transitions.csv", report)


if __name__ == "__main__":
    main()
