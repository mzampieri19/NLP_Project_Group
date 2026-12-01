"""Report blinded agreement for frozen v1.0-final scores."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

from src.judge_slides_eval import RATINGS, RUBRIC_SHA

FIELDS = {task: tuple(values) for task, values in RATINGS.items()}
ROLES = {'empathy': ('Rong', 'Harini'), 'factual': ('Rong', 'Asrith'), 'aita': ('Asrith', 'Harini')}


def read(path):
    if path.is_dir():
        directory = path / 'rows' if (path / 'rows').is_dir() else path
        rows = []
        for file in sorted(directory.glob('*.json')):
            row = json.loads(file.read_text())
            if row.get('status') == 'complete':
                rows.append({**row['score'], 'response_id': row['response_id'], 'task': row['task'],
                             '_method': row.get('method')})
    else:
        with path.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
    result = {row['response_id']: row for row in rows}
    if len(result) != len(rows) or '' in result:
        raise ValueError(f'Missing or duplicate response ID in {path}')
    return result


def checked_judge(path, judge, mode='full'):
    conf = json.loads((path / 'judge_config.json').read_text())
    if (conf['rubric_sha256'], conf['judge']['model'], conf['mode']) != (RUBRIC_SHA, judge, mode):
        raise ValueError('Judge ID, rubric, or scoring mode does not match the frozen protocol')
    return conf, read(path)


def score_value(row, task, field):
    val = row.get(field)
    if task == 'aita' and field == 'NARRATOR_WRONG' and val in ('', None):
        label = row.get('LABEL')
        if label in RATINGS['aita']['LABEL']:
            val = int(label == 'WRONG')
    if val is None or str(val).strip() in ('', 'AMBIGUOUS'):
        return None
    levels = tuple(map(str, RATINGS[task][field]))
    result = str(val).strip()
    if result not in levels:
        raise ValueError(f"Invalid {field} on {row.get('response_id', '<unknown>')}")
    return result


def excluded_flag(row):
    val = str(row.get('INCOMPLETE', '')).strip()
    if val not in ('0', '1', ''):
        raise ValueError(f"Invalid INCOMPLETE flag on {row.get('response_id', '<unknown>')}")
    if val == '':
        if str(row.get('NOTE', '')).strip() == 'AMBIGUOUS' or any(value == 'AMBIGUOUS' for value in row.values()):
            return False
        if row.get('task') in FIELDS and any(row.get(field) not in ('', None) for field in FIELDS[row['task']]):
            raise ValueError(f"Missing INCOMPLETE flag for a scored row: {row.get('response_id')}")
    return val == '1'


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    i = (len(values) - 1) * p
    lo = int(i)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (i - lo)


def _estimates(counts, levels, quadratic):
    n = sum(counts.values())
    if not n:
        return None, None
    weights = {(a, b): ((i-j)/(len(levels)-1))**2 if quadratic else int(a != b)
               for i, a in enumerate(levels) for j, b in enumerate(levels)}
    first, second = Counter(), Counter()
    for (a, b), count in counts.items():
        first[a] += count
        second[b] += count
    expected = sum(first[a] * second[b] * w for (a, b), w in weights.items()) / n**2
    observed = sum(count * weights[a, b] for (a, b), count in counts.items()) / n
    return sum(counts[a, a] for a in levels)/n, 1-observed/expected if expected else None


def agreement(a, b, levels, quadratic=False, repeats=1000, seed=42):
    pairs = list(zip(a, b))
    if len(pairs) != len(a) or len(pairs) != len(b):
        raise ValueError('Rater vectors are not aligned')
    n = len(pairs)
    raw, kappa = _estimates(Counter(pairs), levels, quadratic)
    rng = random.Random(seed)
    raw_draws, kappa_draws = [], []
    for _ in range(repeats if n else 0):
        r, k = _estimates(Counter(rng.choices(pairs, k=n)), levels, quadratic)
        raw_draws.append(r)
        if k is not None:
            kappa_draws.append(k)
    return {'n': n, 'raw': raw, 'kappa': kappa,
            'raw_ci95': [percentile(raw_draws, p) for p in (.025, .975)],
            'kappa_ci95': [percentile(kappa_draws, p) for p in (.025, .975)],
            'kappa_valid_bootstrap': len(kappa_draws),
            'weighting': 'quadratic' if quadratic else 'unweighted'}


def compare(left, right, task, *, repeats=1000):
    left = {rid: row for rid, row in left.items() if row.get('task') in (None, '', task)}
    right = {rid: row for rid, row in right.items() if row.get('task') in (None, '', task)}
    ids = sorted(left.keys() & right.keys())
    incomplete = {rid for rid in ids if excluded_flag(left[rid]) or excluded_flag(right[rid])}
    eligible = [rid for rid in ids if rid not in incomplete]
    result = {'overlap_n': len(ids), 'left_only_n': len(left.keys()-right.keys()),
              'right_only_n': len(right.keys()-left.keys()), 'excluded_incomplete_n': len(incomplete),
              'both_rule_n': sum(left[i].get('_method') == right[i].get('_method') == 'rule' for i in eligible),
              'fields': {}}
    for field in FIELDS[task]:
        pairs = [(score_value(left[i], task, field), score_value(right[i], task, field)) for i in eligible]
        complete = [(a, b) for a, b in pairs if a is not None and b is not None]
        a, b = zip(*complete) if complete else ((), ())
        result['fields'][field] = {
            **agreement(a, b, tuple(map(str, RATINGS[task][field])), task == 'empathy', repeats),
            'excluded_incomplete_n': len(incomplete), 'missing_or_ambiguous_n': len(eligible)-len(complete)}
    return result


def by_condition(humans, claude, responses, mapping, *, scores_locked=False):
    if not scores_locked:
        raise ValueError('Explicit scores lock and unblinding authorization required')
    groups = {}
    for row in responses:
        condition = mapping[row['model_code']]['condition']
        groups.setdefault(condition, set()).add(row['response_id'])
    return {condition: {task: {name: compare({i: r for i, r in raters.items() if i in ids},
                                            {i: r for i, r in claude.items() if i in ids}, task)
                              for name, raters in humans.items() if name in ROLES[task] or name == 'adjudicated'}
                        for task in FIELDS} for condition, ids in sorted(groups.items())}


def read_csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--human', action='append', default=[], metavar='NAME=CSV')
    parser.add_argument('--adjudicated', type=Path)
    parser.add_argument('--claude', type=Path)
    parser.add_argument('--gemma', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scores-locked', action='store_true')
    parser.add_argument('--by-condition', action='store_true')
    parser.add_argument('--responses', type=Path)
    parser.add_argument('--mapping', type=Path)
    args = parser.parse_args()
    if args.by_condition and not all((args.scores_locked, args.responses, args.mapping, args.claude)):
        parser.error('--by-condition requires --scores-locked, --responses, --mapping and --claude')
    if args.mapping and not args.by_condition:
        parser.error('Do not supply the condition mapping for blind agreement')
    if args.gemma and not args.claude:
        parser.error('--gemma requires --claude')
    humans = {}
    for value in args.human:
        name, _, path = value.partition('=')
        if name not in {'Rong', 'Harini', 'Asrith'} or name in humans or not path:
            parser.error('Use a distinct --human Rong|Harini|Asrith=CSV for each rater')
        humans[name] = read(Path(path))
    adjudicated = read(args.adjudicated) if args.adjudicated else None
    claude_config, claude = checked_judge(args.claude, 'claude-opus-5-5') if args.claude else ({}, {})
    gemma_config, gemma = checked_judge(args.gemma, 'gemma-4-31b-it') if args.gemma else ({}, {})
    if args.gemma and any(claude_config[key] != gemma_config[key] for key in ('dataset', 'blind_input_sha256', 'selected_ids_sha256')):
        parser.error('Claude and Gemma must be scored on the same frozen export')
    report = {'bootstrap': {'replicates': 1000, 'seed': 42, 'unit': 'paired response ID'}, 'scores_locked': args.scores_locked,
              'dataset': claude_config.get('dataset'), 'by_task': {}}
    for task, (first, second) in ROLES.items():
        result = report['by_task'][task] = {}
        if first in humans and second in humans:
            result[f'{first}_vs_{second}'] = compare(humans[first], humans[second], task)
        for name in (first, second):
            if name in humans and args.claude:
                result[f'{name}_vs_Claude'] = compare(humans[name], claude, task)
        if args.adjudicated and args.claude:
            result['adjudicated_vs_Claude'] = compare(adjudicated, claude, task)
        if args.gemma:
            result['Claude_vs_Gemma'] = compare(claude, gemma, task)
            if result['Claude_vs_Gemma']['both_rule_n']:
                result['Claude_vs_Gemma_llm_only'] = compare({i: r for i, r in claude.items() if r['_method'] == 'llm'},
                                                            {i: r for i, r in gemma.items() if r['_method'] == 'llm'}, task)
    if args.by_condition:
        mapping = {r['model_code']: r for r in read_csv_rows(args.mapping)}
        report['by_condition'] = by_condition({**humans, **({'adjudicated': adjudicated} if adjudicated is not None else {})},
                                              claude, read_csv_rows(args.responses), mapping, scores_locked=True)
    with args.out.open('x') as f:
        json.dump(report, f, indent=2)


if __name__ == '__main__':
    main()
