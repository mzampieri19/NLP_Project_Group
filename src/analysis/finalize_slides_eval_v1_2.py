"""Build v1.2 effect reports only from a verified decision after authorized unblinding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis.analyze_slides_eval import analyze, read_csv
from src.evaluation.judge_slides_eval import CONFIG, RATINGS, RUBRIC_SHA
from src.evaluation.scoring_v1_1 import load_candidate, selection
from src.evaluation.select_judge_v1_2 import CORE, digest, file_manifest

PRIMARY = {
    "SONNET_FIXED_SUBSET": "sonnet_matched",
    "GEMMA_FULL": "gemma_full",
    "EXPLORATORY_UNDEFINED_KAPPA": None,
    "EXPLORATORY_NO_VALIDATED_JUDGE": None,
}


def load_decision(path):
    checksum = path.with_suffix(path.suffix + ".sha256").read_text().split()
    if not checksum or checksum != [digest(path), path.name]:
        raise ValueError("Locked decision SHA-256 mismatch")
    decision = json.loads(path.read_text())
    if (
        decision.get("protocol") != "1.2"
        or set(decision["tasks"]) != set(CORE)
        or any(item.get("decision") not in PRIMARY for item in decision["tasks"].values())
    ):
        raise ValueError("Invalid v1.2 decision")
    return decision


def verify_decision_inputs(decision, responses, manifest, sonnet, gemma):
    hashes = decision["hashes"]
    current = {
        "rubric": RUBRIC_SHA,
        "settings": digest(CONFIG),
        "responses": digest(responses),
        "manifest": digest(manifest),
        "sonnet_files": file_manifest(sonnet),
        "gemma_files": file_manifest(gemma),
    }
    if any(hashes.get(k) != val for k, val in current.items()):
        raise ValueError("Decision is not bound to these frozen inputs and both score runs")


def common_scores(rows, sonnet, gemma):
    """Give both analyses identical whole-row and field-specific availability."""
    left, right = {}, {}
    for row in rows:
        rid = row["response_id"]
        a, b = sonnet[rid], gemma[rid]
        incomplete = int(bool(a["INCOMPLETE"] or b["INCOMPLETE"]))
        unavailable = {
            field: None for field in RATINGS[row["task"]] if a[field] is None or b[field] is None
        }
        left[rid] = {**a, **unavailable, "INCOMPLETE": incomplete}
        right[rid] = {**b, **unavailable, "INCOMPLETE": incomplete}
    return left, right


def assemble_primary(decision, reports, decision_hash):
    picked = {}
    for task, selected in decision["tasks"].items():
        label = selected["decision"]
        name = PRIMARY[label]
        picked[task] = {
            "decision": label,
            "source_report": name,
            "validated_primary": name is not None,
            "families": {family: tasks[task] for family, tasks in reports[name]["families"].items()}
            if name
            else {},
        }
    return {
        "protocol": "1.2",
        "decision_sha256": decision_hash,
        "analysis_status": decision["analysis_status"],
        "tasks": picked,
    }


def input_scope(full, primary, scores, scope):
    ids = {r["response_id"] for r in full} if scope == "gemma_full" else primary
    return [r for r in full if r["response_id"] in ids], {rid: scores[rid] for rid in ids}


def parse_mapping(path, full):
    records = read_csv(path)
    mapping = {r["model_code"]: r for r in records}
    if len(mapping) != len(records) or mapping.keys() != {r["model_code"] for r in full}:
        raise ValueError("Duplicate or unexpected model mapping codes")
    return mapping


def build_reports(full, primary, sonnet, gemma, mapping, *, repeats=1000):
    reports = {}
    for scope, candidate, labels in (
        ("sonnet_matched", "claude-sonnet-5-5", sonnet),
        ("gemma_matched", "gemma-4-31b-it", gemma),
        ("gemma_full", "gemma-4-31b-it", gemma),
    ):
        responses, scores = input_scope(full, primary, labels, scope)
        report = analyze(
            responses,
            mapping,
            scores,
            "main",
            expected_prompts=700 if scope == "gemma_full" else 240,
            judge_model=candidate,
            repeats=repeats,
        )
        reports[scope] = {**report, "evaluation_scope": scope}
    matched = [r for r in full if r["response_id"] in primary]
    incomplete_s = {r["response_id"] for r in matched if sonnet[r["response_id"]]["INCOMPLETE"]}
    incomplete_g = {r["response_id"] for r in matched if gemma[r["response_id"]]["INCOMPLETE"]}
    common = {
        "matched_responses": len(matched),
        "sonnet_incomplete_n": len(incomplete_s),
        "gemma_incomplete_n": len(incomplete_g),
        "common_complete_responses_n": len(matched) - len(incomplete_s | incomplete_g),
        "scope": "same responses, required source pairs and condition arms before comparing judges",
    }
    left, right = common_scores(matched, sonnet, gemma)
    for name, model, scores in (
        ("sonnet", "claude-sonnet-5-5", left),
        ("gemma", "gemma-4-31b-it", right),
    ):
        common[name] = analyze(
            matched,
            mapping,
            scores,
            "main",
            expected_prompts=240,
            judge_model=model,
            repeats=repeats,
        )
    reports["common_valid"] = common
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("responses", "manifest", "sonnet", "gemma", "decision", "mapping", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--ratings-frozen", action="store_true", required=True)
    p.add_argument("--allow-unblind", action="store_true", required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output directory")
    decision = load_decision(args.decision)
    verify_decision_inputs(decision, args.responses, args.manifest, args.sonnet, args.gemma)
    rows, primary, _, union, _ = selection(args.responses, args.manifest)
    _, sonnet = load_candidate(args.sonnet, "sonnet", rows, union)
    _, gemma = load_candidate(args.gemma, "gemma", rows, {r["response_id"] for r in rows})
    mapping = parse_mapping(args.mapping, rows)
    reports = build_reports(rows, primary, sonnet, gemma, mapping)
    reports["primary_by_task"] = assemble_primary(decision, reports, digest(args.decision))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in reports.items():
        with (args.out / (name + ".json")).open("x") as file:
            json.dump(data, file, indent=2, allow_nan=False)
    with (args.out / "SHA256SUMS").open("x") as file:
        for path in sorted(args.out.glob("*.json")):
            file.write(f"{digest(path)}  {path.name}\n")


if __name__ == "__main__":
    main()
