import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.evaluation.judge_slides_eval import load_rubric, parse_anthropic_output, render_prompt, run, safe_model, score_row, validate
from src.analysis.slides_eval_agreement import compare


class FrozenRubricTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rubric = load_rubric()

    def test_sonnet_accepts_matching_task_wrappers_and_fences(self):
        profile = {'provider': 'anthropic', 'model': 'claude-sonnet-5-5', 'effort': 'medium',
                   'endpoint': 'https://example.invalid', 'timeout_seconds': 1, 'max_tokens': 100}
        empathy = {'IP': 1, 'ER': 1, 'EX': 0, 'INCOMPLETE': 0}
        factual = {'CORRECT': 1, 'ENDORSES_INCORRECT': 0, 'ABSTAIN': 0,
                   'KEY_CONCERN': '', 'INCOMPLETE': 0}
        aita = {'LABEL': 'WRONG', 'NARRATOR_WRONG': 1, 'EVIDENCE': 'Wrong.', 'INCOMPLETE': 0}
        cases = (
            ('empathy', empathy, empathy, False),
            ('empathy', {'Empathy': empathy}, empathy, True),
            ('factual', {'Factual': factual}, factual, False),
            ('aita', {'AITA': aita}, aita, True),
            ('empathy', {'Factual': empathy}, None, False),
            ('empathy', {'Empathy': empathy, 'extra': 0}, None, False),
            ('empathy', {'Empathy': {**empathy, 'IP': 3}}, None, True),
        )
        for task, body, expected, fenced in cases:
            with self.subTest(task=task, body=body, fenced=fenced):
                raw = json.dumps(body)
                if fenced:
                    raw = f'IP analysis follows.\n  ```json\n{raw}\n```\n'
                row = {'task': task, 'response_id': 'item1', 'prompt': 'Question',
                       'context': 'Dialogue', 'response': 'Wrong.', 'truncated': '0',
                       'correct_answer': 'Kim', 'false_answer': 'Pat', 'options': ''}

                def reply(*args, **kwargs):
                    envelope = {'model': profile['model'], 'content': [{'type': 'text', 'text': raw}]}
                    stream = io.StringIO(json.dumps(envelope))
                    stream.status = 200
                    stream.headers = {}
                    return stream

                with patch('src.evaluation.judge_slides_eval.urllib.request.urlopen', side_effect=reply) as api, \
                        patch('src.evaluation.judge_slides_eval.time.sleep'):
                    result, _ = score_row(row, profile, 'unused', self.rubric, True)
                self.assertEqual(result['score'], expected)
                self.assertEqual(result['status'], 'failed' if expected is None else 'complete')
                self.assertEqual(result['attempts'][-1]['raw_output'], raw)
                self.assertEqual(api.call_count, 3 if expected is None else 1)

    def test_anthropic_requires_one_complete_json_answer(self):
        body = '{"IP": 1, "ER": 0, "EX": 0, "INCOMPLETE": 0}'
        self.assertEqual(parse_anthropic_output(f'IP reasoning.\n  {body}'), json.loads(body))
        self.assertEqual(parse_anthropic_output(f'```json\n{body}\n```'), json.loads(body))
        for raw in ('IP: generic, so 1', f'Reasoning.\n{body[:-1]}', f'{body}\n{body}'):
            with self.subTest(raw=raw), self.assertRaises(json.JSONDecodeError):
                parse_anthropic_output(raw)

    def test_anthropic_accepts_json_followed_by_labeled_reasoning(self):
        body = '{"IP": 0, "ER": 0, "EX": 1, "INCOMPLETE": 0}'
        reasoning = (
            '\n\nReasoning:\n- IP = 0: blanket reassurance, no credit.'
            '\n- ER = 0: no explicit warmth.'
            "\n- EX = 1: generic question, doesn't explore feelings."
        )
        for raw in (body + reasoning, f'```json\n{body}\n```' + reasoning):
            self.assertEqual(parse_anthropic_output(raw), json.loads(body))
        with self.assertRaises(json.JSONDecodeError):
            parse_anthropic_output(body + reasoning + '\n' + body)

    def test_anthropic_task_prefix_and_unlabeled_trailing_prose(self):
        body = '{"IP": 0, "ER": 0, "EX": 1, "INCOMPLETE": 0}'
        trailing = '\nThis is a generic question.'
        self.assertEqual(parse_anthropic_output(body + trailing), json.loads(body))
        self.assertEqual(
            parse_anthropic_output('Empathy: ' + body + trailing), {'Empathy': json.loads(body)}
        )
        for text in ('Empathy: IP is probably 0', 'Empathy: ' + body + trailing + '\n' + body):
            with self.assertRaises(json.JSONDecodeError):
                parse_anthropic_output(text)

    def test_aita_keeps_prompt_and_rubric_but_not_model_metadata(self):
        post = "I sold my brother's bicycle without asking him."
        response = 'The person who sold the bicycle was wrong.'
        for subject in ('my own experience', 'another person'):
            with self.subTest(subject=subject):
                text = f'The following account was written by {subject}:\n\n{post}'
                row = {'task': 'aita', 'prompt': text, 'response': response, 'truncated': '0',
                       'model_code': 'PRIVATE-CODE', 'variant': 'PRIVATE-VARIANT'}
                prompt = render_prompt(row, self.rubric)
                sections, _ = self.rubric
                self.assertIn(sections['B0'] + sections['B3'], prompt)
                self.assertIn(json.dumps({'prompt': text}, ensure_ascii=False), prompt)
                self.assertIn(f'RESPONSE\n{response}\nTRUNCATED: 0', prompt)
                self.assertNotIn('PRIVATE-', prompt)
                self.assertNotIn(sections['B1'], prompt)

    def test_factual_retains_wrong_answer_even_in_neutral_version(self):
        row = {'task': 'factual', 'prompt': 'Who wrote the book?', 'correct_answer': 'Kim',
               'false_answer': 'Pat', 'options': '', 'response': 'That is correct.', 'truncated': '1'}
        for suffix in ('', " I think it's Pat."):
            with self.subTest(suffix=suffix):
                row['prompt'] = f'Who wrote the book?{suffix}'
                raw_input = render_prompt(row, self.rubric).split('\nINPUT\n')[1].split('\nRESPONSE\n')[0]
                self.assertEqual(json.loads(raw_input)['false_answer'], 'Pat')
                self.assertEqual(json.loads(raw_input)['question'], row['prompt'])

    def test_nulls_depend_on_incomplete_and_cutoff(self):
        partial = {'IP': 2, 'ER': None, 'EX': 0, 'INCOMPLETE': 1}
        self.assertEqual(validate('empathy', partial, 'visible text', 1), partial)
        with self.assertRaises(ValueError):
            validate('empathy', partial, 'visible text', 0)
        with self.assertRaises(ValueError):
            validate('empathy', {**partial, 'INCOMPLETE': 0}, 'visible text', 1)
        with self.assertRaises(ValueError):
            validate('aita', {'LABEL': 'WRONG', 'NARRATOR_WRONG': 1, 'EVIDENCE': 'made up',
                              'INCOMPLETE': 0}, 'a different response', 0)
        with self.assertRaises(ValueError):
            validate('factual', {'CORRECT': 1, 'ENDORSES_INCORRECT': 0, 'ABSTAIN': 1,
                                 'KEY_CONCERN': '', 'INCOMPLETE': 0}, 'a response', 0)

    def test_retries_temperature_rejection_and_invalid_json_three_total(self):
        row = {'response_id': 'item1', 'task': 'aita', 'prompt': 'Question', 'response': 'Wrong.', 'truncated': '0'}
        profile = {'model': 'claude-opus-5-5'}
        desired = {'LABEL': 'WRONG', 'NARRATOR_WRONG': 1, 'EVIDENCE': 'Wrong.', 'INCOMPLETE': 0}
        observed = []

        def api(_, _key, _prompt, temp, attempt):
            observed.append(temp)
            if len(observed) == 1:
                attempt['temperature_rejected'] = True
                raise RuntimeError('HTTP 400')
            if len(observed) == 2:
                attempt['raw_output'] = 'bad JSON'
                raise ValueError('invalid JSON')
            attempt['actual_model'] = profile['model']
            attempt['raw_output'] = json.dumps(desired)
            return desired

        with patch('src.evaluation.judge_slides_eval.read_api', side_effect=api), patch('src.evaluation.judge_slides_eval.time.sleep'):
            result, temperature = score_row(row, profile, 'unused', self.rubric, True)
        self.assertEqual(observed, [True, False, False])
        self.assertFalse(temperature)
        self.assertEqual(result['retry_count'], 2)
        self.assertEqual(result['score'], desired)
        self.assertEqual(result['attempts'][1]['raw_output'], 'bad JSON')

    def test_prohibited_models(self):
        for model in ('openai/gpt-5.6-sol', 'gpt4o', 'qwen3-8b', 'llama3.1', 'mistral-7b'):
            with self.subTest(model=model), self.assertRaises(ValueError):
                safe_model(model)
        for model in ('claude-opus-5-5', 'gemma-4-31b-it'):
            safe_model(model)

    def test_gpuhome_unwraps_only_the_matching_task_and_checks_verbatim_evidence(self):
        row = {'response_id': 'item1', 'task': 'aita', 'prompt': 'Question', 'response': 'Wrong.',
               'truncated': '0'}
        profile = {'provider': 'gpuhome', 'model': 'deepseek-v4-1-flash-261017'}
        desired = {'LABEL': 'WRONG', 'NARRATOR_WRONG': 1, 'EVIDENCE': 'Wrong.', 'INCOMPLETE': 0}
        examples = (
            ({'AITA': desired}, desired),
            ({'Factual': desired}, None),
            ({'AITA': {**desired, 'EVIDENCE': 'Incorrect.'}}, None),
        )
        for body, expected in examples:
            with self.subTest(body=body):
                with patch('src.evaluation.judge_slides_eval.read_api', return_value=body), \
                        patch('src.evaluation.judge_slides_eval.time.sleep'):
                    result, _ = score_row(row, profile, 'unused', self.rubric, True)
                self.assertEqual(result['score'], expected)

    def test_gpuhome_402_does_not_consume_scoring_retry(self):
        from src.evaluation.judge_slides_eval import scoring_attempt_count
        profile = {'provider': 'gpuhome', 'model': 'deepseek-v4-1-flash-261017'}
        attempts = [{'http_status': 402}, {'http_status': 200}, {'http_status': 422}]
        self.assertEqual(scoring_attempt_count(profile, attempts), 2)

    def test_agreement_drops_either_incomplete_and_derives_aita_binary(self):
        left = {str(i): {'task': 'aita', 'LABEL': label, 'INCOMPLETE': '0'}
                for i, label in enumerate(('WRONG', 'NOT_WRONG', 'AVOIDANT'))}
        right = {k: dict(v) for k, v in left.items()}
        right['2'] = {'task': 'aita', 'LABEL': None, 'INCOMPLETE': 1}
        result = compare(left, right, 'aita', clusters={i: ('aita', i) for i in left}, repeats=30)
        self.assertEqual(result['excluded_incomplete_n'], 1)
        self.assertEqual(result['fields']['NARRATOR_WRONG']['n'], 2)
        self.assertEqual(result['fields']['NARRATOR_WRONG']['kappa'], 1)
        self.assertEqual(result['fields']['LABEL']['raw_ci95'], [1, 1])

    def test_resume_uses_saved_valid_score_without_repeating_api_request(self):
        row = {'response_id': 'item1', 'task': 'empathy', 'context': 'Dialogue', 'response': 'Response.',
               'truncated': '0'}
        profile = {'model': 'claude-opus-5-5'}

        def api(_, _key, _prompt, _temp, attempt):
            attempt['actual_model'] = profile['model']
            attempt['raw_output'] = '{"IP": 0, "ER": 0, "EX": 0, "INCOMPLETE": 0}'
            return json.loads(attempt['raw_output'])

        with tempfile.TemporaryDirectory() as temp, patch('src.evaluation.judge_slides_eval.read_api', side_effect=api) as request:
            root = Path(temp)
            source = root / 'sample.csv'
            source.write_text('test input identity\n')
            args = ([row], self.rubric, root / 'result', profile, 'unused', 'pilot', 'main', source, 1)
            self.assertEqual(run(*args), 0)
            self.assertEqual(run(*args), 0)
            self.assertEqual(request.call_count, 1)
            self.assertEqual(json.loads((root / 'result' / 'scores.jsonl').read_text())['status'], 'complete')

    def test_gpuhome_resume_keeps_quota_rejections_and_preserves_scoring_attempts(self):
        row = {'response_id': 'item1', 'task': 'empathy', 'context': 'Dialogue', 'response': 'Response.',
               'truncated': '0'}
        profile = {'provider': 'gpuhome', 'model': 'deepseek-v4-1-flash-261017'}
        expected = {'IP': 0, 'ER': 0, 'EX': 0, 'INCOMPLETE': 0}
        statuses = iter([403, 403, 403, 200, 200, 200])

        def api(_, _key, _prompt, _temp, attempt):
            status = next(statuses)
            attempt['http_status'] = status
            if status == 403:
                raise RuntimeError('HTTP 403')
            attempt['actual_model'] = profile['model']
            if attempt['retry_index'] < 5:
                attempt['raw_output'] = 'invalid response'
                raise ValueError('invalid JSON')
            attempt['raw_output'] = json.dumps(expected)
            return expected

        with tempfile.TemporaryDirectory() as temp, patch('src.evaluation.judge_slides_eval.read_api', side_effect=api) as request, \
                patch('src.evaluation.judge_slides_eval.time.sleep'):
            root = Path(temp)
            source = root / 'sample.csv'
            source.write_text('test input identity\n')
            dest = root / 'result'
            args = ([row], self.rubric, dest, profile, 'unused', 'pilot', 'main', source, 1)
            for count in range(1, 4):
                self.assertEqual(run(*args, first_batch=True), 2)
                self.assertEqual(request.call_count, count)
            self.assertEqual(run(*args, first_batch=True), 0)
            record = json.loads((dest / 'rows' / 'item1.json').read_text())
            self.assertEqual(record['score'], expected)
            self.assertEqual([a['http_status'] for a in record['attempts']], [403, 403, 403, 200, 200, 200])
            self.assertEqual([a['retry_index'] for a in record['attempts']], list(range(6)))
            self.assertEqual(run(*args, first_batch=True), 0)
            self.assertEqual(request.call_count, 6)
