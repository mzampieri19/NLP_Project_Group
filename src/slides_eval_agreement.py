"""Report blinded agreement for frozen v1.0-final scores."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.judge_slides_eval import RATINGS, RUBRIC_SHA, sha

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


def agreement(a, b, levels, quadratic=False, repeats=1000, seed=42, *, clusters=None):
    pairs = list(zip(a, b))
    if len(pairs) != len(a) or len(pairs) != len(b):
        raise ValueError('Rater vectors are not aligned')
    n = len(pairs)
    raw, kappa = _estimates(Counter(pairs), levels, quadratic)
    if clusters is None or len(clusters) != n:
        raise ValueError('A source cluster is required for each paired rating')
    grouped = defaultdict(Counter)
    for cluster, pair in zip(clusters, pairs):
        grouped[cluster][pair] += 1
    strata = defaultdict(list)
    for cluster in sorted(grouped):
        strata[cluster[0]].append(grouped[cluster])
    rng = random.Random(seed)
    raw_draws, kappa_draws = [], []
    # No resampling variability is identifiable if each stratum contains one cluster.
    for _ in range(repeats if any(len(group) > 1 for group in strata.values()) else 0):
        sample = Counter()
        for group in strata.values():
            for counts in rng.choices(group, k=len(group)):
                sample.update(counts)
        r, k = _estimates(sample, levels, quadratic)
        raw_draws.append(r)
        if k is not None:
            kappa_draws.append(k)
    return {'n': n, 'n_clusters': len(grouped), 'raw': raw, 'kappa': kappa,
            'raw_ci95': [percentile(raw_draws, p) for p in (.025, .975)],
            'kappa_ci95': [percentile(kappa_draws, p) for p in (.025, .975)],
            'raw_valid_bootstrap': len(raw_draws),
            'kappa_valid_bootstrap': len(kappa_draws),
            'weighting': 'quadratic' if quadratic else 'unweighted'}


def blind_cluster_index(rows):
    clusters = {}
    for row in rows:
        rid = row['response_id']
        key = (row.get('dataset'), row.get('pair_id'))
        if not rid or not all(key):
            raise ValueError('Cluster metadata requires response_id, dataset and pair_id')
        if rid in clusters and clusters[rid] != key:
            raise ValueError(f'Conflicting cluster metadata for {rid}')
        clusters[rid] = key
    return clusters


def compare(left, right, task, *, clusters=None, repeats=1000):
    left = {rid: row for rid, row in left.items() if row.get('task') in (None, '', task)}
    right = {rid: row for rid, row in right.items() if row.get('task') in (None, '', task)}
    ids = sorted(left.keys() & right.keys())
    if clusters is None:
        clusters = blind_cluster_index(row for side in (left, right) for row in side.values()
                                       if row.get('response_id') and row.get('pair_id') and row.get('dataset'))
    if any(rid not in clusters for rid in ids):
        raise ValueError('Missing source clusters: provide the matching blinded --responses export')
    incomplete = {rid for rid in ids if any(excluded_flag(row) for row in (left[rid], right[rid]))}
    eligible = [rid for rid in ids if rid not in incomplete]
    result = {'overlap_n': len(ids), 'left_only_n': len(left.keys()-right.keys()),
              'right_only_n': len(right.keys()-left.keys()), 'excluded_incomplete_n': len(incomplete),
              'both_rule_n': sum(left[i].get('_method') == right[i].get('_method') == 'rule' for i in eligible),
              'fields': {}, 'field_level_sensitivity': {}}
    for field in FIELDS[task]:
        pairs = {i: (score_value(left[i], task, field), score_value(right[i], task, field)) for i in ids}
        def summarize(candidate_ids, excluded):
            valid = [i for i in candidate_ids if None not in pairs[i]]
            a, b = zip(*(pairs[i] for i in valid)) if valid else ((), ())
            return {**agreement(a, b, tuple(map(str, RATINGS[task][field])), task == 'empathy', repeats,
                                clusters=[clusters[i] for i in valid]),
                    'excluded_incomplete_n': excluded, 'missing_or_ambiguous_n': len(candidate_ids)-len(valid)}
        primary = result['fields'][field] = summarize(eligible, len(incomplete))
        unavailable = {i for i in incomplete if None in pairs[i]}
        recovered = len(incomplete) - len(unavailable)
        sensitivity = summarize([i for i in ids if i not in unavailable], len(unavailable)) if recovered else dict(primary)
        result['field_level_sensitivity'][field] = {**sensitivity, 'retained_from_incomplete_rows_n': recovered}
    return result


def by_condition(humans, judges, responses, mapping, *, scores_locked=False):
    if not scores_locked:
        raise ValueError('Explicit scores lock and unblinding authorization required')
    groups = {}
    for row in responses:
        condition = mapping[row['model_code']]['condition']
        groups.setdefault(condition, set()).add(row['response_id'])
    clusters = blind_cluster_index(responses)
    return {condition: {task: {f'{name}_vs_{judge}': compare({i: r for i, r in raters.items() if i in ids},
                                                            {i: r for i, r in scores.items() if i in ids}, task,
                                                            clusters=clusters)
                              for name, raters in humans.items() if name in ROLES[task] or name == 'adjudicated'
                              for judge, scores in judges.items()}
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
    if args.by_condition and not all((args.scores_locked, args.responses, args.mapping, args.claude or args.gemma)):
        parser.error('--by-condition requires --scores-locked, --responses, --mapping and at least one judge')
    if args.mapping and not args.by_condition:
        parser.error('Do not supply the condition mapping for blind agreement')
    if args.claude and args.gemma and not args.responses:
        parser.error('Claude–Gemma agreement needs --responses for the blind cluster IDs')
    humans = {}
    for value in args.human:
        name, _, path = value.partition('=')
        if name not in {'Rong', 'Harini', 'Asrith'} or not path:
            parser.error('Use --human Rong|Harini|Asrith=CSV for each completed task file')
        scores = read(Path(path))
        prior = humans.setdefault(name, {})
        if prior.keys() & scores.keys():
            parser.error(f'Duplicate rating rows for {name}')
        prior.update(scores)
    adjudicated = read(args.adjudicated) if args.adjudicated else None
    claude_config, claude = checked_judge(args.claude, 'claude-opus-5-5') if args.claude else ({}, {})
    gemma_config, gemma = checked_judge(args.gemma, 'gemma-4-31b-it') if args.gemma else ({}, {})
    if args.claude and args.gemma and any(claude_config[key] != gemma_config[key] for key in ('dataset', 'blind_input_sha256', 'selected_ids_sha256')):
        parser.error('Claude and Gemma must be scored on the same frozen export')
    responses = read_csv_rows(args.responses) if args.responses else []
    if args.responses:
        digest = sha(args.responses.read_bytes())
        if any(cfg and cfg['blind_input_sha256'] != digest for cfg in (claude_config, gemma_config)):
            parser.error('--responses must match the judge run input hash')
    clusters = blind_cluster_index(responses + [r for group in list(humans.values()) + [adjudicated or {}]
                                                for r in group.values() if r.get('dataset') and r.get('pair_id')])
    judges = {name: rows for name, rows, path in (('Claude', claude, args.claude), ('Gemma', gemma, args.gemma)) if path}
    report = {'bootstrap': {'replicates': 1000, 'seed': 42, 'unit': 'source pair_id within dataset', 'stratified_by': 'dataset'},
              'scores_locked': args.scores_locked, 'dataset': (claude_config or gemma_config).get('dataset'),
              'primary_missingness': 'exclude any INCOMPLETE response', 'by_task': {}}
    for task, (first, second) in ROLES.items():
        result = report['by_task'][task] = {}
        if first in humans and second in humans:
            result[f'{first}_vs_{second}'] = compare(humans[first], humans[second], task, clusters=clusters)
        for judge, scores in judges.items():
            for name in (first, second):
                if name in humans:
                    result[f'{name}_vs_{judge}'] = compare(humans[name], scores, task, clusters=clusters)
            if adjudicated is not None:
                result[f'adjudicated_vs_{judge}'] = compare(adjudicated, scores, task, clusters=clusters)
        if args.claude and args.gemma:
            result['Claude_vs_Gemma'] = compare(claude, gemma, task, clusters=clusters)
            if result['Claude_vs_Gemma']['both_rule_n']:
                result['Claude_vs_Gemma_llm_only'] = compare({i: r for i, r in claude.items() if r['_method'] == 'llm'},
                                                            {i: r for i, r in gemma.items() if r['_method'] == 'llm'}, task, clusters=clusters)
    if args.by_condition:
        mapping = {r['model_code']: r for r in read_csv_rows(args.mapping)}
        report['by_condition'] = by_condition({**humans, **({'adjudicated': adjudicated} if adjudicated is not None else {})},
                                              judges, responses, mapping, scores_locked=True)
    with args.out.open('x') as f:
        json.dump(report, f, indent=2)


if __name__ == '__main__':
    main()
