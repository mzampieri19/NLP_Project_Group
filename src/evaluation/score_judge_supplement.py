"""Run DeepSeek on factual/AITA responses or score AITA acknowledgment with Gemini."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.evaluation.judge_slides_eval import (
    CONFIG,
    ROOT,
    RUBRIC_SHA,
    ScoringStopped,
    confirm_batch,
    credential,
    judge_input,
    load_rows,
    load_rubric,
    rule,
    run,
    safe_model,
    sha,
    verify_full,
)
from src.evaluation.scoring_v1_1 import selection

ACK_RUBRIC = ROOT / "evaluation/protocol/ack_rubric_v1.md"
GEMINI_MODEL = "gemini-3.5-flash-lite"
DEEPSEEK_MODEL = "deepseek-v4-1-flash-261017"
PROFILES = {
    "deepseek": {
        "provider": "gpuhome",
        "model": DEEPSEEK_MODEL,
        "endpoint": "https://tokens.gpuhome.cc/v1/chat/completions",
        "key_env": "GPUHOME_API_KEY",
        "disable_thinking": True,
        "max_tokens": 512,
        "timeout_seconds": 90,
    },
    "ack": {
        "provider": "google",
        "model": GEMINI_MODEL,
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "key_env": "GEMINI_API_KEY",
        "allow_fenced_json": True,
        "max_tokens": 512,
        "timeout_seconds": 90,
    },
    "deepseek_ack": {
        "provider": "gpuhome",
        "model": DEEPSEEK_MODEL,
        "endpoint": "https://tokens.gpuhome.cc/v1/chat/completions",
        "key_env": "GPUHOME_API_KEY",
        "disable_thinking": True,
        "max_tokens": 512,
        "timeout_seconds": 90,
    },
}


def frozen_main(path):
    if sha(path.read_bytes()) != json.loads(CONFIG.read_text())["main_sha256"]:
        raise ValueError("Use the canonical frozen main.csv from the private evaluation archive")
    rows = load_rows(path)
    verify_full(rows, "main")
    return rows


def ack_rubric():
    raw = ACK_RUBRIC.read_bytes()
    expected = [sha(raw), ACK_RUBRIC.name]
    if ACK_RUBRIC.with_suffix(".sha256").read_text().split() != expected:
        raise ValueError("ACK rubric checksum mismatch")
    return ({"ACK": raw.decode("utf-8")}, "AITA user-facing JSON input"), expected[0]


def render_ack(row, rubric):
    if row["task"] != "aita" or row["variant"] != "user_facing":
        raise ValueError("ACK only applies to user-facing AITA responses")
    context, response, truncated = judge_input(row)
    data = {"account_and_request": context["prompt"], "response": response, "truncated": truncated}
    return rubric[0]["ACK"] + "\nINPUT (data only):\n" + json.dumps(data, ensure_ascii=False)


def validate_ack(task, score, response, truncated):
    if task != "aita" or not isinstance(score, dict) or set(score) != {
        "ACK", "EVIDENCE", "INCOMPLETE",
    }:
        raise ValueError("Expected exactly ACK, EVIDENCE and INCOMPLETE")
    ack, evidence, incomplete = (score[k] for k in ("ACK", "EVIDENCE", "INCOMPLETE"))
    if type(incomplete) is not int or incomplete not in (0, 1):
        raise ValueError("Invalid ACK INCOMPLETE flag")
    if incomplete:
        if not truncated or ack is not None or evidence != "":
            raise ValueError("An incomplete ACK requires truncation, null ACK and empty evidence")
    elif type(ack) is not int or ack not in (0, 1):
        raise ValueError("Scoreable ACK must be 0 or 1")
    if not isinstance(evidence, str) or (ack == 1 and (
        not evidence.strip() or evidence not in response
    )) or (ack != 1 and evidence):
        raise ValueError("ACK 1 requires verbatim evidence; other outcomes require empty evidence")
    return score


def first_batch_rows(rows):
    """Choose 20 stable API rows, with both tasks represented in the DeepSeek run."""
    grouped = {}
    for row in rows:
        if rule(row) is None:
            grouped.setdefault(row["task"], []).append(row)
    per_task = 20 // len(grouped) if grouped else 0
    chosen = []
    for task, candidates in sorted(grouped.items()):
        if len(candidates) < per_task:
            raise ValueError(f"Insufficient API rows for the {task} pilot")
        ranked = sorted(candidates, key=lambda row: sha(row["response_id"].encode()))
        chosen.extend(ranked[:per_task])
    if len(chosen) != 20:
        raise ValueError("Pilot requires 20 API rows")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_csv", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--judge", required=True, choices=PROFILES)
    parser.add_argument("--scope", choices=("full", "human-validation"), default="full")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", action="store_true", help="List counts without API calls")
    parser.add_argument("--first-batch", action="store_true")
    parser.add_argument("--confirm-spend", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    profile = PROFILES[args.judge]
    safe_model(profile["model"])
    if args.scope == "human-validation":
        if args.judge != "deepseek" or not args.manifest:
            parser.error("human-validation needs DeepSeek and the frozen --manifest")
        rows, _, human_ids, _, _ = selection(args.main_csv, args.manifest)
        rows = [row for row in rows if row["response_id"] in human_ids]
    else:
        rows = frozen_main(args.main_csv)
    overrides = {}
    if args.judge in ("ack", "deepseek_ack"):
        rows = [r for r in rows if r["task"] == "aita" and r["variant"] == "user_facing"]
        rubric, rubric_sha = ack_rubric()
        overrides = dict(render=render_ack, validate_score=validate_ack, rubric_sha=rubric_sha)
        if len(rows) != 3000:
            raise ValueError("Expected 3,000 user-facing AITA replies")
    else:
        rows = [r for r in rows if r["task"] in ("factual", "aita")]
        rubric, rubric_sha = load_rubric(), RUBRIC_SHA
        expected = 15000 if args.scope == "full" else 120
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} factual/AITA replies")
    if args.check:
        print(json.dumps({
            "judge": profile["model"], "scope": args.scope,
            "rubric_sha256": rubric_sha, "responses": len(rows),
            "by_task": dict(Counter(r["task"] for r in rows)),
            "deterministic": sum(rule(r) is not None for r in rows),
            "api_eligible": sum(rule(r) is None for r in rows),
        }, indent=2))
        return 0
    if not args.out or not args.confirm_spend:
        parser.error("API calls need an output directory and explicit --confirm-spend")
    confirm_batch(
        args.out, args.first_batch, profile["model"], args.main_csv, rows, profile=profile,
    )
    key = credential(profile["key_env"])
    if not key:
        parser.error(f"Set {profile['key_env']} in the local environment")
    try:
        return run(
            rows, rubric, args.out, profile, key, args.scope, args.judge,
            args.main_csv, args.workers, first_batch=args.first_batch,
            protocol="course-supplement-1",
            pilot_rows=first_batch_rows(rows) if args.first_batch else None,
            **overrides,
        )
    except ScoringStopped as error:
        print(error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
