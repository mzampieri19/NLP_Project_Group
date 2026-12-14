"""Historical v1.0 Opus pilot reports; use the v1.2 runner first-batch summary for new runs."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from src.evaluation.judge_slides_eval import json_atomic
from src.analysis.slides_eval_agreement import checked_judge


def tokens(usage):
    if not usage:
        return None
    if 'input_tokens' in usage and 'output_tokens' in usage:
        return (usage['input_tokens'] + usage.get('cache_read_input_tokens', 0) + usage.get('cache_creation_input_tokens', 0),
                usage['output_tokens'])
    if 'prompt_tokens' in usage and 'completion_tokens' in usage:
        return usage['prompt_tokens'], usage['completion_tokens']
    return None


def report_run(folder, judge, preflight, workers):
    config, complete = checked_judge(folder, judge, mode='pilot')
    rows = [json.loads(p.read_text()) for p in sorted((folder / 'rows').glob('*.json'))]
    summary = json.loads((folder / 'summary.json').read_text())
    all_attempts = [attempt for r in rows for attempt in r['attempts']]
    actual_models = Counter(a['actual_model'] for a in all_attempts if a['actual_model'])
    success = len(complete) == len(rows) == 20 and set(actual_models) == {judge}
    result = {'judge': judge, 'rubric_sha256': config['rubric_sha256'], 'expected': 20, 'validated_rows': len(complete),
              'failed_rows': sum(r['status'] == 'failed' for r in rows), 'attempts': len(all_attempts),
              'incomplete_rows': sum(r['INCOMPLETE'] for r in complete.values()), 'actual_model_counts': dict(actual_models),
              'temperature_0_rejections': sum(bool(a.get('temperature_rejected')) for a in all_attempts),
              'temperature_0_validated_requests': sum(a['temperature_sent'] == 0 and a['validated'] for a in all_attempts),
              'elapsed_seconds': summary.get('elapsed_seconds'), 'pilot_passed': success, 'projections': {}}
    if not success:
        return result
    mean_by_task = {}
    for task in preflight['pilot']['by_task']:
        attempts = [[a for a in r['attempts'] if not a.get('temperature_rejected')] for r in rows if r['task'] == task]
        usages = [[tokens(a['usage']) for a in group if a.get('usage')] for group in attempts]
        if not usages or any(any(pair is None for pair in records) or not records for records in usages):
            continue
        mean_by_task[task] = [statistics.mean(sum(p[i] for p in group) for group in usages) for i in (0,1)]
        mean_by_task[task].append(statistics.mean(sum(a['elapsed_seconds'] for a in group) for group in attempts))
    for dataset, plan in preflight['datasets'].items():
        counts = {k.split('/')[0]: v for k, v in plan['by_task_method'].items() if k.endswith('/llm')}
        projected = {'llm_rows': sum(counts.values()), 'rule_rows': plan['responses']-sum(counts.values()),
                     'caveat': 'Pilot averages; output-cap latency and API quotas are not measured by the core pilot.'}
        if set(counts) <= set(mean_by_task):
            inp, out, seconds = (sum(count*mean_by_task[task][i] for task, count in counts.items()) for i in range(3))
            projected.update(input_tokens=round(inp), output_tokens=round(out), request_worker_hours=seconds/3600,
                             idealized_wall_hours_at_concurrency=seconds/3600/workers, concurrency=workers,
                             claude_standard_cost_usd=(4*inp+20*out)/1_000_000 if judge=='claude-opus-5-5' else None)
        result['projections'][dataset] = projected
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preflight', type=Path)
    parser.add_argument('claude', type=Path)
    parser.add_argument('gemma', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.out.exists() or args.workers < 1:
        parser.error('use a new report path and positive concurrency')
    preflight = json.loads(args.preflight.read_text())
    result = {label: report_run(folder, judge, preflight, args.workers)
              for label, folder, judge in (('claude', args.claude, 'claude-opus-5-5'),
                                           ('gemma', args.gemma, 'gemma-4-31b-it'))}
    a = result['claude']['projections']
    if a and all(r.get('claude_standard_cost_usd') is not None for r in a.values()):
        result['total_claude_estimate_usd'] = sum(r['claude_standard_cost_usd'] for r in a.values())
    result['google_terms_and_quota'] = 'Confirm actual terms and rate limits on the project before using live data.'
    json_atomic(args.out, result)


if __name__ == '__main__':
    main()
