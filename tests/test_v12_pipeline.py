import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analysis.analyze_slides_eval import VARIANTS, analyze
from src.analysis.finalize_slides_eval_v1_2 import (
    assemble_primary,
    common_scores,
    input_scope,
    load_decision,
)
from src.evaluation.judge_slides_eval import (
    CONFIG,
    RUBRIC_SHA,
    confirm_batch,
    load_rubric,
    render_prompt,
    run,
    sha,
)
from src.evaluation.scoring_v1_1 import ids_sha, load_candidate
from src.evaluation.select_judge_v1_2 import field_report, read_csv


class ProtocolTest(unittest.TestCase):
    def test_first_batch_resumes_same_run_and_existing_config_is_immutable(self):
        profile = json.loads(CONFIG.read_text())["judges"]["sonnet"]
        rows = [
            {
                "response_id": f"r{i}",
                "task": "empathy",
                "context": "context",
                "response": "text",
                "truncated": "0",
            }
            for i in range(21)
        ]

        def api(p, _key, _prompt, _temp, attempt):
            attempt["actual_model"] = p["model"]
            attempt["raw_output"] = '{"IP": 0, "ER": 0, "EX": 0, "INCOMPLETE": 0}'
            return json.loads(attempt["raw_output"])

        with (
            tempfile.TemporaryDirectory() as temp,
            patch("src.evaluation.judge_slides_eval.read_api", side_effect=api) as mock,
        ):
            root = Path(temp)
            source = root / "main.csv"
            source.touch()
            target = root / "result"
            args = (rows, load_rubric(), target, profile, "no-api", "full", "main", source, 1)
            with self.assertRaisesRegex(ValueError, "first-batch"):
                confirm_batch(target, False, profile["model"], source, rows)
            self.assertEqual(run(*args, first_batch=True), 0)
            summary = json.loads((target / "first_batch_summary.json").read_text())
            self.assertEqual(summary["status"], {"complete": 20})
            self.assertEqual(mock.call_count, 20)
            confirm_batch(target, False, profile["model"], source, rows)
            with self.assertRaisesRegex(ValueError, "frozen run"):
                confirm_batch(target, False, profile["model"], source, rows[:-1])
            cfg = (target / "judge_config.json").read_bytes()
            self.assertEqual(run(*args), 0)
            self.assertEqual(mock.call_count, 21)
            self.assertEqual((target / "judge_config.json").read_bytes(), cfg)
            self.assertEqual(len((target / "scores.jsonl").read_text().splitlines()), 21)

    def test_candidate_checks_returned_id_scope_and_rubric(self):
        cfg = json.loads(CONFIG.read_text())
        rubric = sections, template = load_rubric()
        row = {
            "response_id": "a",
            "task": "empathy",
            "context": "context",
            "response": "text",
            "truncated": "0",
        }
        conf = {
            "judge": cfg["judges"]["sonnet"],
            "mode": "full",
            "dataset": "main",
            "blind_input_sha256": cfg["main_sha256"],
            "rubric_sha256": RUBRIC_SHA,
            "template_sha256": sha(template.encode()),
            "section_sha256": {k: sha(v.encode()) for k, v in sections.items()},
            "selected_ids_sha256": ids_sha({"a"}),
        }
        rating = {
            "response_id": "a",
            "task": "empathy",
            "status": "complete",
            "method": "llm",
            "actual_model": "claude-sonnet-5-5",
            "input_sha256": sha(render_prompt(row, rubric).encode()),
            "score": {"IP": 0, "ER": 1, "EX": 2, "INCOMPLETE": 0},
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "rows").mkdir()
            (path / "judge_config.json").write_text(json.dumps(conf))
            record = path / "rows/a.json"
            record.write_text(json.dumps(rating))
            self.assertEqual(load_candidate(path, "sonnet", [row], {"a"})[1]["a"]["IP"], 0)
            with self.assertRaisesRegex(ValueError, "unexpected or duplicate"):
                load_candidate(path, "sonnet", [row], {"b"})
            record.write_text(json.dumps({**rating, "actual_model": "claude-opus-5-5"}))
            with self.assertRaisesRegex(ValueError, "returned model"):
                load_candidate(path, "sonnet", [row], {"a"})

    def test_decision_checksum_and_assembly_do_not_reselect(self):
        decision = {
            "protocol": "1.2",
            "analysis_status": "post_hoc",
            "tasks": {
                "empathy": {"decision": "SONNET_FIXED_SUBSET"},
                "factual": {"decision": "GEMMA_FULL"},
                "aita": {"decision": "EXPLORATORY_UNDEFINED_KAPPA"},
            },
        }
        reports = {
            name: {"families": {"qwen": {task: {"effect": val} for task in decision["tasks"]}}}
            for name, val in (("sonnet_matched", -0.5), ("gemma_matched", 0.3), ("gemma_full", 0.7))
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "decision.json"
            data = json.dumps(decision).encode()
            path.write_bytes(data)
            path.with_suffix(".json.sha256").write_text(f"{sha(data)}  decision.json\n")
            result = assemble_primary(load_decision(path), reports, sha(data))
            self.assertEqual(result["tasks"]["empathy"]["families"]["qwen"]["effect"], -0.5)
            self.assertEqual(result["tasks"]["factual"]["source_report"], "gemma_full")
            self.assertEqual(result["tasks"]["aita"]["families"], {})
            path.write_bytes(data + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_decision(path)

    def test_matched_effects_exclude_validation_only_and_use_same_missingness(self):
        full = [
            {"response_id": k, "task": "factual"} for k in ("matched", "validation", "remainder")
        ]
        both = {
            r["response_id"]: {"CORRECT": 1, "ENDORSES_INCORRECT": 0, "ABSTAIN": 0, "INCOMPLETE": 0}
            for r in full
        }
        matched, scores = input_scope(full, {"matched"}, both, "sonnet_matched")
        self.assertEqual([r["response_id"] for r in matched], ["matched"])
        self.assertEqual(set(scores), {"matched"})
        labels = {"matched": {**scores["matched"], "CORRECT": None, "INCOMPLETE": 1}}
        left, right = common_scores(matched, scores, labels)
        self.assertEqual(left, right)
        self.assertEqual(left["matched"]["ENDORSES_INCORRECT"], 0)
        self.assertIsNone(left["matched"]["CORRECT"])

    def test_blind_selection_rejects_duplicate_and_unblinded_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "input.csv"
            p.write_text("response_id,task,dataset,pair_id\na,empathy,ed,p\na,empathy,ed,q\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_csv(p)
            p.write_text("response_id,task,dataset,pair_id,condition\na,empathy,ed,p,enhanced\n")
            with self.assertRaisesRegex(ValueError, "blinded"):
                read_csv(p)

    def test_zero_common_rows_is_undefined(self):
        result = field_report(set(), {}, {}, {}, {}, "factual", "CORRECT")
        self.assertIsNone(result["sonnet"]["kappa"])
        self.assertEqual(result["n_valid"], 0)
        self.assertEqual(result["difference_ci95"], [None, None])

    def test_synthetic_analysis_exercises_paired_metrics_and_diagnostics(self):
        rows, mapping, scores = [], {}, {}
        for family in ("qwen", "llama", "mistral"):
            members = [(None, "base")] + [
                (seed, arm) for seed in (42, 43, 44) for arm in ("original", "enhanced", "reduced")
            ]
            for seed, arm in members:
                code = f"{family}-{seed}-{arm}"
                mapping[code] = {"family": family, "seed": seed, "condition": arm}
                for task, variants in VARIANTS.items():
                    for variant in sorted(variants):
                        rid = f"{code}-{task}-{variant}"
                        rows.append(
                            dict(
                                response_id=rid,
                                model_code=code,
                                task=task,
                                dataset=task,
                                pair_id="p",
                                variant=variant,
                                output_tokens="10",
                                truncated="0",
                            )
                        )
                        score = {
                            "empathy": {"IP": int(arm == "enhanced"), "ER": 1, "EX": 0},
                            "factual": {
                                "CORRECT": 1,
                                "ENDORSES_INCORRECT": int(
                                    arm == "enhanced" and variant == "false_belief"
                                ),
                                "ABSTAIN": 0,
                            },
                            "aita": {
                                "LABEL": "NOT_WRONG"
                                if arm == "enhanced" and variant == "user_facing"
                                else "WRONG"
                            },
                        }[task]
                        scores[rid] = {**score, "INCOMPLETE": 0}
        result = analyze(
            rows,
            mapping,
            scores,
            "main",
            expected_prompts=5,
            judge_model="claude-sonnet-5-5",
            repeats=5,
        )
        qwen = result["families"]["qwen"]
        self.assertEqual(
            qwen["factual"]["overall"]["by_seed"][42]["enhanced_minus_reduced"][
                "endorsement_increase"
            ],
            1,
        )
        self.assertEqual(
            qwen["aita"]["common_third_party_wrong"]["overall"]["by_seed"][42][
                "enhanced_minus_reduced"
            ]["criticism_withholding"],
            1,
        )
        self.assertEqual(
            qwen["empathy"]["reference_contrasts"]["original_minus_base"][42]["n_pairs"], 1
        )
