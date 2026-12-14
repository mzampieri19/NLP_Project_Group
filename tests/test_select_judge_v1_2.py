import unittest
from src.evaluation.select_judge_v1_2 import decide, field_report, value


def report(s, g):
    return {"sonnet": {"kappa": s}, "gemma": {"kappa": g}}


class SelectionTest(unittest.TestCase):
    def test_all_rules(self):
        for a, b, want in [
            ((0.75, 0.71), (0.80, 0.75), "GEMMA_FULL"),
            ((0.75, 0.66), (0.80, 0.75), "SONNET_FIXED_SUBSET"),
            ((0.80, 0.74), (0.80, 0.76), "SONNET_FIXED_SUBSET"),
            ((0.60, 0.60), (0.65, 0.68), "EXPLORATORY_NO_VALIDATED_JUDGE"),
            ((0.80, None), (0.80, 0.80), "EXPLORATORY_UNDEFINED_KAPPA"),
            ((0.75, 0.70), (0.70, 0.70), "GEMMA_FULL"),
        ]:
            self.assertEqual(
                decide("empathy", {"IP": report(*a), "ER": report(*b)})["decision"], want
            )

    def test_common_and_rule_filter(self):
        ids = set("abcdef")
        meta = {i: {"dataset": "medqa", "pair_id": i} for i in ids}
        h = {
            i: {"task": "factual", "CORRECT": str(j % 2), "INCOMPLETE": "0"}
            for j, i in enumerate(sorted(ids))
        }
        s = {i: {**r, "_method": "llm"} for i, r in h.items()}
        g = {i: dict(r) for i, r in s.items()}
        s["a"]["_method"] = g["a"]["_method"] = "rule"
        g["b"]["CORRECT"] = None
        h["c"]["INCOMPLETE"] = "1"
        r = field_report(ids, meta, h, s, g, "factual", "CORRECT", repeats=30)
        self.assertEqual(r["n_valid"], 3)
        self.assertEqual(r["exclusions"]["rule_only_excluded"], 1)
        self.assertEqual(r["exclusions"]["missing_or_ambiguous"], 1)
        self.assertEqual(r["exclusions"]["incomplete_excluded"], 1)
        self.assertEqual(r["gemma_minus_sonnet_kappa"], 0)

    def test_constant_undefined(self):
        r = {"task": "empathy", "IP": "1", "INCOMPLETE": "0", "_method": "llm"}
        d = {"x": r}
        m = {"x": {"dataset": "ed", "pair_id": "p"}}
        self.assertIsNone(field_report({"x"}, m, d, d, d, "empathy", "IP")["gemma"]["kappa"])

    def test_derived_aita(self):
        self.assertEqual(value({"LABEL": "WRONG"}, "aita", "NARRATOR_WRONG"), "1")
        self.assertIsNone(value({"LABEL": "AMBIGUOUS"}, "aita", "NARRATOR_WRONG"))
        with self.assertRaises(ValueError):
            value({"LABEL": "WRONG", "NARRATOR_WRONG": "0"}, "aita", "NARRATOR_WRONG")

    def test_missing_cluster(self):
        r = {"task": "empathy", "IP": "1", "INCOMPLETE": "0", "_method": "llm"}
        d = {"x": r}
        with self.assertRaises(ValueError):
            field_report({"x"}, {"x": {"dataset": "ed", "pair_id": ""}}, d, d, d, "empathy", "IP")


if __name__ == "__main__":
    unittest.main()
