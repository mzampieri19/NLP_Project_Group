"""Stage new v1.0-final scoring inputs using only the released blind archives."""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from src.evaluation.judge_slides_eval import CONFIG, FIELDS, ROOT, RUBRIC, RATINGS, load_rows, load_rubric, pilot_sample, render_prompt, rule, sha, verify_full
from src.analysis.slides_eval_agreement import ROLES

ARCHIVES = {
    'core_seed42': ('seed42_team_blind_8400.zip', 'responses_blinded_{task}.csv'),
    'core_seeds43_44': ('extra-seeds-v1/extra_seeds_team_blind_12600.zip', 'responses_blinded_{task}.csv'),
    'qwen_seed42_cap_sensitivity': ('qwen-core-cap2048-v1/sensitivity_2048_blind.zip', 'responses_2048_{task}_blinded.csv'),
}
BLIND_FIELDS = ('response_id', 'item_id', 'pair_id', 'dataset', 'task', 'variant', 'model_code', 'prompt',
                'response', 'context', 'question', 'correct_answer', 'false_answer', 'options', 'correct_option',
                'output_tokens', 'truncated')


def write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def csv_records(text):
    reader = csv.DictReader(io.StringIO(text, newline=''))
    return reader.fieldnames, list(reader)


def archive_rows(source):
    status = json.loads((ROOT / 'config/evaluation/evaluation_run_status.json').read_text())
    groups, hashes = {}, {}
    for key, (archive, pattern) in ARCHIVES.items():
        raw = (source / archive).read_bytes()
        digest = sha(raw)
        if digest != status['runs'][key]['team_archive_sha256']:
            raise ValueError(f'Frozen archive mismatch: {archive}')
        hashes[archive] = digest
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            groups[key] = []
            for task in FIELDS:
                name = pattern.format(task=task)
                matches = [entry for entry in z.namelist() if Path(entry).name == name]
                if len(matches) != 1:
                    raise ValueError(f'Expected exactly one {name} in {archive}')
                _, rows = csv_records(z.read(matches[0]).decode('utf-8-sig'))
                assert all(r['task'] == task for r in rows)
                groups[key].extend(rows)
    return groups, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing the released blind archives')
    parser.add_argument('out', type=Path, help='New private destination directory')
    args = parser.parse_args()
    rubric = load_rubric()
    groups, archive_hashes = archive_rows(args.source)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    blind = args.out / 'judge_input'
    blind.mkdir()
    sets = {'main': groups['core_seed42'] + groups['core_seeds43_44'],
            'qwen_cap2048': groups['qwen_seed42_cap_sensitivity']}
    plan = {'archives_sha256': archive_hashes, 'datasets': {}, 'human_sources_sha256': {}}
    for dataset, rows in sets.items():
        path = blind / (dataset + '.csv')
        write_csv(path, BLIND_FIELDS, rows)
        saved = load_rows(path)
        verify_full(saved, dataset)
        counts = Counter((row['task'], 'rule' if rule(row) is not None else 'llm') for row in saved)
        plan['datasets'][dataset] = {'responses': len(saved), 'model_codes': len({r['model_code'] for r in saved}),
                                    'by_task_method': {'/'.join(k): v for k, v in sorted(counts.items())}}
    main_rows = load_rows(blind / 'main.csv')
    cap_rows = load_rows(blind / 'qwen_cap2048.csv')
    if {r['item_id'] for r in main_rows} != {r['item_id'] for r in cap_rows}:
        raise ValueError('Core and output-cap experiment prompts differ')
    sample = pilot_sample(main_rows)
    write_csv(blind / 'pilot_20.csv', BLIND_FIELDS, sample)
    plan['pilot'] = {'n': len(sample), 'n_truncated': sum(int(r['truncated']) for r in sample),
                     'n_distinct_model_codes': len({r['model_code'] for r in sample}),
                     'by_task': dict(Counter(r['task'] for r in sample)),
                     'prompt_utf8_bytes_by_task': {task: [len(render_prompt(r, rubric).encode()) for r in sample if r['task'] == task]
                                                   for task in FIELDS}}
    human = args.out / 'human_packets'
    human.mkdir()
    source_tables = human / 'frozen_samples'
    source_tables.mkdir()
    people = ('Rong', 'Harini', 'Asrith')
    for person in people:
        folder = human / person
        folder.mkdir()
        for file in (RUBRIC, RUBRIC.with_suffix('.sha256')):
            shutil.copyfile(file, folder / file.name)
        (folder / 'README.md').write_text(
            '# Human rating packet\n\n'
            'Use the attached frozen evaluation rubric, v1.0-final, as written. '
            'Use the 60-row file for each assigned task. The 20-row file is the existing smaller alternative, '
            'not an extra assignment. Score independently without seeing the other rater’s labels, '
            'any LLM ratings, or model conditions. Return your files privately.\n\n'
            'Fill the task rating columns and `INCOMPLETE`, and use `NOTE` where the rubric calls for a note. '
            'For factual key issues put `KEY_CONCERN: <reason>` in `NOTE`. The AITA binary flag is derived '
            'from `LABEL` exactly as B3 specifies, so no extra rating column is required. Keep response IDs unchanged.\n', encoding='utf-8')
    for task in FIELDS:
        used_ids = None
        for n in (60, 20):
            name = f'human_blind_{task}_{n}.csv'
            src = args.source / 'team-blind' / name
            src_bytes = src.read_bytes()
            plan['human_sources_sha256'][name] = sha(src_bytes)
            headers, original = csv_records(src_bytes.decode('utf-8-sig'))
            ids = {r['response_id'] for r in original}
            assert len(original) == len(ids) == n and all(r['task'] == task for r in original)
            assert not set(headers) & {'INCOMPLETE', 'NOTE'}
            if n == 60:
                used_ids = ids
            else:
                plan.setdefault('human_20_is_subset_of_60', {})[task] = ids <= used_ids
            dest = source_tables / name
            write_csv(dest, headers + ['INCOMPLETE', 'NOTE'], original)
            verified_headers, saved = csv_records(dest.read_text(encoding='utf-8-sig'))
            assert verified_headers == headers + ['INCOMPLETE', 'NOTE']
            assert [{k: r[k] for k in headers} for r in saved] == original
            assert all(not r['INCOMPLETE'] and not r['NOTE'] for r in saved)
            for person in ROLES[task]:
                shutil.copyfile(dest, human / person / name)
    for person in people:
        folder = human / person
        with zipfile.ZipFile(human / f'{person}_ratings_v1.0-final.zip', 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for file in sorted(folder.iterdir()):
                z.write(file, file.name)
    (args.out / 'preflight.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps(plan, indent=2))


if __name__ == '__main__':
    main()
