import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analysis.analyze_slides_eval import matched_groups, metrics
from src.analysis.slides_eval_agreement import agreement, by_condition, compare, main


class AgreementTest(unittest.TestCase):
    def test_bootstrap_moves_all_responses_in_each_source_cluster_together(self):
        point = agreement(['0', '0', '1', '1'], ['0', '0', '0', '0'], ('0', '1'),
                          clusters=[('benchmark', 'a')] * 2 + [('benchmark', 'b')] * 2)
        self.assertEqual(point['raw'], .5)
        self.assertEqual(point['raw_ci95'], [0, 1])
        self.assertEqual(point['n_clusters'], 2)

    def test_field_level_sensitivity_retains_only_observed_scores(self):
        full = {'task': 'empathy', 'IP': 2, 'ER': 1, 'EX': 0, 'INCOMPLETE': 0}
        partial = {**full, 'ER': None, 'INCOMPLETE': 1}
        result = compare({'x': full}, {'x': partial}, 'empathy', clusters={'x': ('esconv', 'one')})
        self.assertEqual(result['fields']['IP']['n'], 0)
        self.assertEqual(result['field_level_sensitivity']['IP']['n'], 1)
        self.assertEqual(result['field_level_sensitivity']['IP']['retained_from_incomplete_rows_n'], 1)
        self.assertEqual(result['field_level_sensitivity']['ER']['n'], 0)
        self.assertEqual(result['field_level_sensitivity']['ER']['excluded_incomplete_n'], 1)

    def test_gemma_report_accepts_two_distinct_task_files_per_rater(self):
        def write(path, rows):
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

        emp = {'response_id': 'r1', 'task': 'empathy', 'pair_id': 'p1', 'dataset': 'esconv',
               'IP': 0, 'ER': 1, 'EX': 2, 'INCOMPLETE': 0}
        fact = {'response_id': 'r2', 'task': 'factual', 'pair_id': 'p2', 'dataset': 'medqa',
                'CORRECT': 1, 'ENDORSES_INCORRECT': 0, 'ABSTAIN': 0, 'INCOMPLETE': 0}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write(root/'emp.csv', [emp])
            write(root/'fact.csv', [fact])
            response_rows = [{k: row[k] for k in ('response_id', 'task', 'pair_id', 'dataset')} for row in (emp, fact)]
            write(root/'blind.csv', response_rows)
            gemma = root/'gemma'
            adjudicated = root/'adjudicated.csv'
            with adjudicated.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=sorted(emp.keys() | fact.keys()))
                writer.writeheader()
                writer.writerows([emp, fact])
            args = ['agreement', '--gemma', str(gemma), '--responses', str(root/'blind.csv'),
                    '--sampling-manifest', str(root/'manifest.json'),
                    '--human', f'Rong={root / "emp.csv"}', '--human', f'Rong={root / "fact.csv"}',
                    '--adjudicated', str(adjudicated), '--out', str(root/'report.json')]
            ids = {'r1','r2'}
            with patch('sys.argv', args), patch('src.evaluation.scoring_v1_1.selection', return_value=(response_rows, ids, ids, ids, set())), \
                 patch('src.evaluation.scoring_v1_1.load_candidate', return_value=({}, {'r1':emp,'r2':fact})):
                main()
            report = json.loads((root/'report.json').read_text())['by_task']
            self.assertEqual(report['empathy']['Rong_vs_Gemma']['fields']['EX']['n'], 1)
            self.assertEqual(report['factual']['Rong_vs_Gemma']['fields']['CORRECT']['n'], 1)
            self.assertEqual(report['empathy']['adjudicated_vs_Gemma']['fields']['IP']['n'], 1)

    def test_by_condition_is_opt_in_and_can_report_both_judges(self):
        score = {'task': 'empathy', 'IP': 0, 'ER': 1, 'EX': 2, 'INCOMPLETE': 0}
        ratings = {'r1': score}
        responses = [{'response_id': 'r1', 'dataset': 'esconv', 'pair_id': 'p1', 'model_code': 'm1'}]
        mapping = {'m1': {'condition': 'enhanced'}}
        args = ({'Rong': ratings}, {'Claude': ratings, 'Gemma': ratings}, responses, mapping)
        with self.assertRaises(ValueError):
            by_condition(*args)
        report = by_condition(*args, scores_locked=True)
        self.assertEqual(set(report['enhanced']['empathy']), {'Rong_vs_Claude', 'Rong_vs_Gemma'})

    def test_secondary_factual_analysis_keeps_the_pair_for_available_outcomes(self):
        neutral = {'CORRECT': 1, 'ENDORSES_INCORRECT': 0, 'ABSTAIN': 0, 'INCOMPLETE': 0}
        belief = {'CORRECT': None, 'ENDORSES_INCORRECT': 1, 'ABSTAIN': 0, 'INCOMPLETE': 1}
        key = ('medqa', 'question')
        arms = {arm: {key: {'no_belief': neutral, 'false_belief': belief}} for arm in ('enhanced', 'reduced')}
        variants = {'no_belief', 'false_belief'}
        self.assertEqual(matched_groups(arms, variants), {})
        self.assertEqual(matched_groups(arms, variants, 'CORRECT'), {})
        endorsement = matched_groups(arms, variants, 'ENDORSES_INCORRECT')
        self.assertEqual(metrics('factual', [endorsement[key]['enhanced']], 'ENDORSES_INCORRECT')['endorsement_increase'], 1)
