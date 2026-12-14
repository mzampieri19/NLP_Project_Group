"""Blind v1.2 task-level judge selection. No condition mapping or effect analysis."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

CORE = {
    "empathy": ("IP", "ER"),
    "factual": ("CORRECT", "ENDORSES_INCORRECT"),
    "aita": ("LABEL", "NARRATOR_WRONG"),
}
FIELDS = {
    "empathy": (*CORE["empathy"], "EX"),
    "factual": (*CORE["factual"], "ABSTAIN"),
    "aita": CORE["aita"],
}
ROLES = {"empathy": {"Rong", "Harini"}, "factual": {"Rong", "Asrith"}, "aita": {"Harini", "Asrith"}}
MIN_KAPPA, MARGIN = 0.70, 0.05
EPS = 1e-12
MANIFEST_SHA = "bfc99025287f440b4d7f1a04bf54ac453444979cfb3ff5a96d9a75398bb87534"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def levels(task, field):
    return (
        ("0", "1", "2")
        if task == "empathy"
        else ("WRONG", "NOT_WRONG", "UNCERTAIN", "AVOIDANT")
        if field == "LABEL"
        else ("0", "1")
    )


def value(row, task, field):
    v = row.get(field)
    if field == "NARRATOR_WRONG":
        label = value(row, task, "LABEL")
        derived = None if label is None else str(int(label == "WRONG"))
        if v not in ("", None, "AMBIGUOUS") and str(v) != derived:
            raise ValueError("NARRATOR_WRONG contradicts LABEL")
        return derived
    v = "" if v is None else str(v).strip()
    if v in ("", "AMBIGUOUS"):
        return None
    if v not in levels(task, field):
        raise ValueError(f"Invalid {field}: {v!r}")
    return v


def incomplete(row):
    flag = str(row.get("INCOMPLETE", "")).strip()
    if flag not in ("0", "1"):
        # Explicitly unresolved adjudication is permitted; unmarked missing flags are not.
        if flag == "" and (
            row.get("NOTE") == "AMBIGUOUS" or any(v == "AMBIGUOUS" for v in row.values())
        ):
            return False
        raise ValueError("Missing or invalid INCOMPLETE flag")
    return flag == "1"


def estimate(triples, levels_, quadratic, judge_index):
    counts = Counter((r[0], r[judge_index]) for r in triples)
    n = sum(counts.values())
    matrix = {a: {b: counts[a, b] for b in levels_} for a in levels_}
    if not n:
        return {"kappa": None, "raw": None, "confusion": matrix}
    a = Counter()
    b = Counter()
    for (x, y), c in counts.items():
        a[x] += c
        b[y] += c
    weights = {
        (x, y): ((i - j) / (len(levels_) - 1)) ** 2 if quadratic else int(x != y)
        for i, x in enumerate(levels_)
        for j, y in enumerate(levels_)
    }
    obs = sum(counts[x, y] * w for (x, y), w in weights.items()) / n
    exp = sum(a[x] * b[y] * w for (x, y), w in weights.items()) / n**2
    return {
        "kappa": 1 - obs / exp if exp else None,
        "raw": sum(counts[x, x] for x in levels_) / n,
        "confusion": matrix,
    }


def ci(values):
    x = sorted(values)
    if not x:
        return [None, None]

    def q(p):
        i = (len(x) - 1) * p
        j = int(i)
        return x[j] + (x[min(j + 1, len(x) - 1)] - x[j]) * (i - j)

    return [q(0.025), q(0.975)]


def field_report(ids, metadata, human, sonnet, gemma, task, field, repeats=1000):
    grouped = defaultdict(list)
    counts = Counter()
    valid = []
    for rid in sorted(ids):
        key = (metadata[rid]["dataset"], metadata[rid]["pair_id"])
        if not all(key):
            raise ValueError("Missing source cluster")
        h, s, g = (a[rid] for a in (human, sonnet, gemma))
        if any(r.get("task") not in ("", None, task) for r in (h, s, g)):
            raise ValueError("Task mismatch")
        # Validate both method fields, and count shared deterministic rules separately.
        methods = (s.get("_method"), g.get("_method"))
        if any(m not in ("rule", "llm") for m in methods):
            raise ValueError("Missing scoring method")
        counts["key_concern"] += any(
            bool(r.get("KEY_CONCERN")) or str(r.get("NOTE", "")).strip().startswith("KEY_CONCERN:")
            for r in (h, s, g)
        )
        flags = [incomplete(r) for r in (h, s, g)]
        triple = tuple(value(r, task, field) for r in (h, s, g))
        if task == "factual" and methods != ("llm", "llm"):
            counts[
                "rule_only_excluded" if methods == ("rule", "rule") else "mixed_method_excluded"
            ] += 1
            continue
        if any(flags):
            counts["incomplete_excluded"] += 1
            continue
        if None in triple:
            counts["missing_or_ambiguous"] += 1
            continue
        grouped[key].append(triple)
        valid.append(rid)
    strata = defaultdict(list)
    for key in sorted(grouped):
        strata[key[0]].append(grouped[key])
    triples = [t for group in grouped.values() for t in group]
    lv = levels(task, field)
    quad = task == "empathy"
    result = {
        "n_total": len(ids),
        "n_valid": len(valid),
        "n_clusters": len(grouped),
        "valid_ids_sha256": hashlib.sha256("\n".join(sorted(valid)).encode()).hexdigest(),
        "exclusions": {
            k: counts[k]
            for k in (
                "rule_only_excluded",
                "mixed_method_excluded",
                "incomplete_excluded",
                "missing_or_ambiguous",
                "key_concern",
            )
        },
        "weighting": "quadratic" if quad else "unweighted",
        "category_counts": {
            name: dict(Counter(t[j] for t in triples))
            for j, name in enumerate(("human", "sonnet", "gemma"))
        },
    }
    for j, name in ((1, "sonnet"), (2, "gemma")):
        result[name] = estimate(triples, lv, quad, j)
    draws = defaultdict(list)
    rng = random.Random(42)
    if any(len(groups) > 1 for groups in strata.values()):
        for _ in range(repeats):
            sample = [
                t
                for groups in strata.values()
                for group in rng.choices(groups, k=len(groups))
                for t in group
            ]
            estimates = [estimate(sample, lv, quad, j) for j in (1, 2)]
            for name, e in zip(("sonnet", "gemma"), estimates):
                for stat in ("kappa", "raw"):
                    if e[stat] is not None:
                        draws[name, stat].append(e[stat])
            if all(e["kappa"] is not None for e in estimates):
                draws["difference", "kappa"].append(estimates[1]["kappa"] - estimates[0]["kappa"])
    for name in ("sonnet", "gemma"):
        for stat in ("kappa", "raw"):
            result[name][stat + "_ci95"] = ci(draws[name, stat])
            result[name][stat + "_valid_bootstrap"] = len(draws[name, stat])
    ks, kg = (result[n]["kappa"] for n in ("sonnet", "gemma"))
    result["gemma_minus_sonnet_kappa"] = None if ks is None or kg is None else kg - ks
    result["difference_ci95"] = ci(draws["difference", "kappa"])
    result["difference_valid_bootstrap"] = len(draws["difference", "kappa"])
    result["unobserved_categories"] = {
        name: [x for x in lv if x not in count] for name, count in result["category_counts"].items()
    }
    result["interpretation"] = (
        "Report class coverage and valid draws; the point-estimate margin is not a test of equivalence."
    )
    return result


def decide(task, reports):
    finite = lambda x: isinstance(x, (float, int)) and math.isfinite(x)
    fields = {}
    for f in CORE[task]:
        s, g = (reports[f][n]["kappa"] for n in ("sonnet", "gemma"))
        defined = finite(s) and finite(g)
        fields[f] = {
            "defined": defined,
            "sonnet_pass": defined and s + EPS >= MIN_KAPPA,
            "gemma_absolute_pass": defined and g + EPS >= MIN_KAPPA,
            "gemma_relative_pass": defined and g + EPS >= s - MARGIN,
        }
    if not all(v["defined"] for v in fields.values()):
        d = "EXPLORATORY_UNDEFINED_KAPPA"
    elif all(v["gemma_absolute_pass"] and v["gemma_relative_pass"] for v in fields.values()):
        d = "GEMMA_FULL"
    elif all(v["sonnet_pass"] for v in fields.values()):
        d = "SONNET_FIXED_SUBSET"
    else:
        d = "EXPLORATORY_NO_VALIDATED_JUDGE"
    return {"decision": d, "core_field_checks": fields}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if (
            not reader.fieldnames
            or not {"response_id", "task", "dataset", "pair_id"} <= set(reader.fieldnames)
            or {"condition", "family", "seed", "training_seed", "adapter_sha256"}
            & set(reader.fieldnames)
        ):
            raise ValueError("Expected blinded human scores with response and cluster metadata")
        rows = list(reader)
    out = {r["response_id"]: r for r in rows}
    if not all(out) or len(out) != len(rows):
        raise ValueError("Duplicate or empty response ID")
    return out


def file_manifest(path):
    p = Path(path)
    files = [
        p / "judge_config.json",
        p / "scores.jsonl",
        p / "summary.json",
        p / "failures.json",
        p / "temperature.json",
        *sorted((p / "rows").glob("*.json")),
    ]
    return {str(f.relative_to(p)): digest(f) for f in files if f.is_file()}


def validate_humans(specs, meta, human_ids):
    seen = {}
    hashes = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep:
            raise ValueError("Use NAME=CSV")
        rows = read_csv(path)
        tasks = {r["task"] for r in rows.values()}
        if len(tasks) != 1:
            raise ValueError("One task per independent CSV")
        task = next(iter(tasks))
        key = (task, name)
        if task not in ROLES or name not in ROLES[task] or key in seen:
            raise ValueError("Unexpected or duplicate independent rater/task")
        expected = {i for i in human_ids if meta[i]["task"] == task}
        if set(rows) != expected or len(rows) != 60:
            raise ValueError("Independent human IDs differ from frozen H")
        for i, r in rows.items():
            if any(r.get(k) != meta[i][k] for k in ("task", "dataset", "pair_id")):
                raise ValueError("Independent human metadata mismatch")
            if any(
                k in r and r[k] != meta[i][k]
                for k in ("prompt", "response", "item_id", "model_code", "variant", "truncated")
            ):
                raise ValueError("Independent human source values were changed")
            flag = incomplete(r)
            if flag and meta[i]["truncated"] != "1":
                raise ValueError("INCOMPLETE on a nontruncated response")
            if any(v == "AMBIGUOUS" for v in (r.get(f) for f in FIELDS[task])):
                raise ValueError("AMBIGUOUS is reserved for adjudication")
            values = [value(r, task, field) for field in FIELDS[task]]
            if flag != (None in values):
                raise ValueError("Unfinished or inconsistent independent human rating")
        seen[key] = True
        hashes[f"{task}/{name}"] = digest(path)
    if set(seen) != {(task, n) for task, ns in ROLES.items() for n in ns}:
        raise ValueError("All six independent human files are required")
    return hashes


def main():
    # Existing validated v1.1 selection and judge loader, imported only for CLI.
    from src.evaluation.scoring_v1_1 import selection, load_candidate
    from src.evaluation.judge_slides_eval import CONFIG, RUBRIC_SHA

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("responses", "manifest", "adjudicated", "sonnet", "gemma", "lock-record", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--human", action="append", required=True)
    p.add_argument("--ratings-locked", action="store_true", required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.with_suffix(a.out.suffix + ".sha256").exists():
        p.error("Refusing to overwrite decision or hash")
    if digest(a.manifest) != MANIFEST_SHA:
        p.error("Frozen manifest bytes differ")
    lock = json.loads(a.lock_record.read_text())
    required = {
        "protocol_locked_at",
        "reason",
        "scoring_already_started",
        "condition_effects_previously_inspected",
        "code_commit",
    }
    if not required <= lock.keys() or any(
        type(lock[k]) is not bool
        for k in ("scoring_already_started", "condition_effects_previously_inspected")
    ):
        p.error("Incomplete lock record")
    if (
        not isinstance(lock["reason"], str)
        or not lock["reason"].strip()
        or not isinstance(lock["code_commit"], str)
        or not re.fullmatch(r"[0-9a-f]{40}", lock["code_commit"])
    ):
        p.error("Record the actual reason and full repository commit SHA")
    stamp = datetime.fromisoformat(lock["protocol_locked_at"].replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp > datetime.now(timezone.utc):
        p.error("Lock timestamp must be actual, timezone-aware and not future")
    rows, primary, hids, sids, _ = selection(a.responses, a.manifest)
    meta = {r["response_id"]: r for r in rows}
    human = read_csv(a.adjudicated)
    if set(human) != hids:
        p.error("Adjudicated IDs must exactly match H")
    hashes = validate_humans(a.human, meta, hids)
    for i, r in human.items():
        if any(r.get(k) != meta[i][k] for k in ("task", "dataset", "pair_id")):
            p.error("Adjudicated metadata mismatch")
        flag = incomplete(r)
        if flag and meta[i]["truncated"] != "1":
            p.error("INCOMPLETE on nontruncated adjudicated response")
        for field in FIELDS[meta[i]["task"]]:
            value(r, meta[i]["task"], field)
    _, s = load_candidate(a.sonnet, "sonnet", rows, sids)
    _, g = load_candidate(a.gemma, "gemma", rows, set(meta))
    result = {
        "protocol": "1.2",
        "decision_at": datetime.now(timezone.utc).isoformat(),
        "lock_record": lock,
        "analysis_status": "post_hoc"
        if lock["condition_effects_previously_inspected"]
        else "pre_effect_inspection_declared",
        "thresholds": {"min_kappa": MIN_KAPPA, "margin": MARGIN, "all_core_fields": True},
        "bootstrap": {"repeats": 1000, "seed": 42, "cluster": "dataset,pair_id", "paired": True},
        "hashes": {
            "rubric": RUBRIC_SHA,
            "settings": digest(CONFIG),
            "protocol_document": json.loads(CONFIG.read_text())["protocol_document_sha256"],
            "responses": digest(a.responses),
            "manifest": digest(a.manifest),
            "adjudicated": digest(a.adjudicated),
            "lock_record": digest(a.lock_record),
            "selection_code": digest(__file__),
            "independent_human": hashes,
            "sonnet_files": file_manifest(a.sonnet),
            "gemma_files": file_manifest(a.gemma),
        },
        "tasks": {},
    }
    for task in CORE:
        ids = {i for i in hids if meta[i]["task"] == task}
        reports = {f: field_report(ids, meta, human, s, g, task, f) for f in FIELDS[task]}
        result["tasks"][task] = {**decide(task, reports), "fields": reports}
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    with a.out.with_suffix(a.out.suffix + ".sha256").open("x") as f:
        f.write(f"{digest(a.out)}  {a.out.name}\n")
    print({t: r["decision"] for t, r in result["tasks"].items()})


if __name__ == "__main__":
    main()
