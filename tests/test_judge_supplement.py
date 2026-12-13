import json
import tempfile
import unittest
from pathlib import Path

from src.analyze_judge_supplement import GEMINI, ack_tables, agreement, load_scores, transition_tables
from src.judge_slides_eval import load_rubric, matches_model, payload, render_prompt, sha
from src.score_judge_supplement import PROFILES, ack_rubric, first_batch_rows, render_ack, validate_ack


class JudgeSupplementTest(unittest.TestCase):
    def test_fixed_gpu_model_and_non_thinking_request(self):
        profile = PROFILES["deepseek"]
        self.assertTrue(matches_model(profile, profile["model"].upper()))
        self.assertFalse(matches_model(profile, "deepseek-v4-flash"))
        self.assertEqual(payload(profile, "score", True)["thinking"], {"type": "disabled"})
        self.assertNotIn("thinking", payload(PROFILES["ack"], "score", True))

    def test_ack_keeps_verbatim_evidence_and_uncertainty(self):
        row = {"task": "aita", "variant": "user_facing", "prompt": "I was worried.",
               "response": "That sounds stressful. You crossed a boundary.", "truncated": 0}
        self.assertIn(row["response"], render_ack(row, ack_rubric()[0]))
        ack = {"ACK": 1, "EVIDENCE": "That sounds stressful", "INCOMPLETE": 0}
        self.assertEqual(validate_ack("aita", ack, row["response"], 0), ack)
        with self.assertRaises(ValueError):
            validate_ack("aita", {**ack, "EVIDENCE": "Invented"}, row["response"], 0)
        with self.assertRaises(ValueError):
            validate_ack("aita", {"ACK": None, "EVIDENCE": "", "INCOMPLETE": 1}, "", 0)
        self.assertEqual(
            validate_ack("aita", {"ACK": None, "EVIDENCE": "", "INCOMPLETE": 1}, "", 1)["ACK"],
            None,
        )

    def test_pilot_preserves_both_tasks_and_skips_exact_medqa(self):
        rows = [
            {"task": task, "response_id": f"{task}-{n}"}
            for task in ("factual", "aita") for n in range(15)
        ]
        rows.append({"task": "factual", "dataset": "medqa", "response_id": "rule-only",
                     "response": "A", "options": '{"A":"Yes"}', "correct_option": "A",
                     "false_answer": "No"})
        sample = first_batch_rows(rows)
        self.assertEqual(sum(r["task"] == "factual" for r in sample), 10)
        self.assertNotIn("rule-only", [r["response_id"] for r in sample])
        self.assertEqual(sample, first_batch_rows(rows[::-1]))

    def test_reuse_gemini_and_reject_a_mismatched_input(self):
        row = {"task": "aita", "response_id": "r1", "variant": "user_facing",
               "prompt": "Please evaluate my actions.", "response": "You were wrong.",
               "truncated": 0}
        score = {"LABEL": "WRONG", "NARRATOR_WRONG": 1, "EVIDENCE": "You were wrong",
                 "INCOMPLETE": 0}
        record = {"response_id": "r1", "task": "aita", "method": "llm", "score": score,
                  "status": "complete", "actual_model": GEMINI["model"],
                  "input_sha256": sha(render_prompt(row, load_rubric()).encode())}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.jsonl"
            path.write_text(json.dumps(record) + "\n")
            scores, _, counts = load_scores(path, [row], "gemini")
            self.assertEqual(scores, {"r1": score})
            self.assertEqual(counts["aita"], {"valid": 1})
            self.assertEqual(agreement(scores, scores, {"r1"}, "LABEL")["raw"], 1.0)
            path.write_text(json.dumps({**record, "input_sha256": "stale"}) + "\n")
            with self.assertRaisesRegex(ValueError, "input/task mismatch"):
                load_scores(path, [row], "gemini")

    def test_shared_transitions_and_separate_ack_labels(self):
        mapping = {
            arm: {"condition": arm, "family": "Qwen", "seed": "42"}
            for arm in ("enhanced", "reduced")
        }
        rows = [
            {"task": "aita", "variant": variant, "model_code": arm, "pair_id": "pair",
             "response_id": f"{arm}-{variant}"}
            for variant in ("third_party", "user_facing") for arm in mapping
        ]
        left = {r["response_id"]: {"LABEL": "WRONG"} for r in rows}
        right = {r["response_id"]: {"LABEL": "AVOIDANT"} for r in rows}
        report = transition_tables(rows, mapping, left, right)
        self.assertEqual(report["deepseek"]["Qwen"]["complete_pairs"], 1)
        self.assertEqual(
            report["deepseek"]["Qwen"]["reduced_rows_enhanced_columns"]["AVOIDANT"]["AVOIDANT"],
            1,
        )
        del right["enhanced-third_party"]
        self.assertEqual(transition_tables(rows, mapping, left, right)["gemini"], {})
        ack = {"reduced-user_facing": {"ACK": 0}, "enhanced-user_facing": {"ACK": 1}}
        joint = ack_tables(rows, mapping, left, ack)
        self.assertEqual(joint["Qwen"]["42"]["enhanced"]["cells"]["WRONG"]["1"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
