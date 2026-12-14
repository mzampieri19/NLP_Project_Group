"""Sync the six completed seed groups into a separate, validated blind package."""
import argparse
import collections
import csv
import hashlib
import json
import random
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from src.evaluation.export_slides_eval import CORE, RATINGS, TASKS, collect, hashfile, write_csv

FAMILIES = ('qwen', 'llama', 'mistral')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('frozen', type=Path)
    p.add_argument('workdir', type=Path)
    args = p.parse_args()
    vol = modal.Volume.from_name('nlp-slides-extra-seeds-v1', environment_name='main')
    work = args.workdir
    combined = work/'owner_only'/'combined'
    new_specs = []
    failures = {}
    entries = []
    progress = {}
    for seed in (43, 44):
        c = json.loads((work/f'seed-{seed}'/'private/configuration.json').read_text())
        new_specs.extend(r for r in c['runs'] if r['seed'] == seed)
        try:
            for info in vol.iterdir(f'/seed-{seed}/private', recursive=True):
                parts = Path(info.path.lstrip('/')).parts
                if len(parts) != 4 or parts[-2] not in FAMILIES:
                    continue
                basename = parts[-1]
                if basename == 'progress.json':
                    raw = json.loads(b''.join(vol.read_file('/'+info.path.lstrip('/'))))
                    progress[seed, parts[-2]] = raw
                elif basename.endswith('.jsonl'):
                    entries.append((info, combined/'private'/parts[-2]/basename))
        except modal.exception.NotFoundError:
            continue
    print({f'{s}/{f}': (r.get('done'), r.get('status'), r.get('failed')) for (s,f),r in progress.items()}, flush=True)
    if len(progress) != 6 or any(r['status'] != 'complete' or r['done'] != 2100 or r['failed'] for r in progress.values()):
        raise SystemExit('Six completed replicas with zero failures are required before export.')
    assert len(new_specs) == len({r['model_code'] for r in new_specs}) == 18

    def download(entry):
        info, local = entry
        local.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temp = local.with_suffix('.part')
        with temp.open('wb') as fd:
            for chunk in vol.read_file('/'+info.path.lstrip('/')):
                fd.write(chunk)
        assert temp.stat().st_size == info.size
        temp.replace(local)

    assert len(entries) == len({f for _, f in entries}) == 270
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, entries))
    cfg = json.loads((args.frozen/'private/configuration.json').read_text())
    for name, expected in cfg['eval_hashes'].items():
        v = combined/name
        shutil.copyfile(args.frozen/name, v)
        assert hashfile(v) == expected
    (combined/'private/configuration.json').write_text(json.dumps(dict(cfg, runs=new_specs), indent=2)+'\n')
    rows, codes, generated, failures = collect(combined, expected_codes=18, response_namespace='slides-extra-seeds-v1')
    assert not failures and len(rows) == generated == 12600
    assert collections.Counter(x['model_code'] for x in rows) == dict.fromkeys(codes, 700)
    assert collections.Counter(x['task'] for x in rows) == dict(empathy=3600, factual=5400, aita=3600)

    key = work/'owner_only'/'model_map.json'
    if not key.exists():
        labels = [f'X{i:02d}' for i in range(1, 19)]
        random.SystemRandom().shuffle(labels)
        key.write_text(json.dumps({b: codes[s] for s,b in zip(sorted(codes), labels, strict=True)}, indent=2)+'\n')
        key.chmod(0o600)
    mapping = {spec['model_code']: blind for blind,spec in json.loads(key.read_text()).items()}
    assert set(mapping) == set(codes) and len(set(mapping.values())) == 18
    for r in rows:
        r['model_code'] = mapping[r['model_code']]
    rows.sort(key=lambda r: hashlib.sha256(r['response_id'].encode()).digest())
    assert len({r['response_id'] for r in rows}) == 12600
    team = work/'team-blind'
    team.mkdir(exist_ok=True)
    files = []
    for task in TASKS:
        file = team/f'responses_blinded_{task}.csv'
        chunk = [r for r in rows if r['task'] == task]
        write_csv(file, chunk, CORE+RATINGS[task]+('cutoff_prevents_rating','rater_note'))
        with file.open(encoding='utf-8', newline='') as fd:
            records = list(csv.DictReader(fd))
        assert len(records) == len(chunk)
        assert all(set(r) == set(CORE+RATINGS[task]+('cutoff_prevents_rating','rater_note')) for r in records)
        assert all(r['model_code'].startswith('X') and r['response'].strip() for r in records)
        files.append(file)
    report = dict(responses=len(rows), codes=len(codes), inputs_per_code=700, cap=512,
                  by_task=dict(collections.Counter(r['task'] for r in rows)),
                  reached_cap=sum(r['truncated'] for r in rows),
                  no_ratings=True, sha256={f.name: hashfile(f) for f in files})
    check = team/'integrity.json'
    check.write_text(json.dumps(report, indent=2)+'\n')
    package = work/'extra_seeds_team_blind_12600.zip'
    tmp = package.with_suffix('.part')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for f in files+[check]:
            z.write(f, f.name)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and set(z.namelist()) == {f.name for f in files+[check]}
    tmp.replace(package)
    print(json.dumps(dict(report, package_sha256=hashfile(package)), indent=2))


if __name__ == '__main__':
    main()
