"""Verify final adapters locally and stage only missing files for seeds 43 and 44."""
import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

NAMES = ('adapter_config.json', 'adapter_model.safetensors')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('frozen', type=Path)
    p.add_argument('training_integrity', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--upload', action='store_true')
    args = p.parse_args()
    cfg = json.loads((args.frozen/'private/configuration.json').read_text())
    proof = json.loads(args.training_integrity.read_text())
    assert proof['verified_runs'] == 27 and proof['verified_local_adapters'] == 189
    runs = {(x['model'], x['condition'], x['seed']): x for x in proof['runs']}
    assert len(runs) == 27
    records = {}
    for seed in (43, 44):
        selected = sorted(k for k in runs if k[-1] == seed)
        assert len(selected) == 9
        codes = [f'M{n:02}' for n in (range(13, 22) if seed == 43 else range(22, 31))]
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        folder = args.out/f'seed-{seed}'/'private'
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        config_file = folder/'configuration.json'
        if config_file.exists():
            old = json.loads(config_file.read_text())['runs']
            mapping = {(r['family'], r['condition'], r['seed']): r['model_code'] for r in old if r['seed'] is not None}
            assert set(mapping) == set(selected) and sorted(mapping.values()) == codes
        else:
            random.SystemRandom().shuffle(codes)
            mapping = dict(zip(selected, codes, strict=True))
        specs = [r for r in cfg['runs'] if r['seed'] is None]
        for family, condition, _ in selected:
            v = runs[family, condition, seed]
            d = Path(v['root'])/'final_adapter'
            weights = sha(d/NAMES[1])
            assert weights == v['adapter_sha256']['final_adapter/adapter_model.safetensors']
            assert weights == v['adapter_sha256']['checkpoint-762/adapter_model.safetensors']
            config_sha = sha(d/NAMES[0])
            assert sha(d.parent/'checkpoint-762'/NAMES[0]) == config_sha
            code = mapping[family, condition, seed]
            specs.append(dict(family=family, condition=condition, seed=seed, adapter_sha256=weights,
                              adapter_config_sha256=config_sha, model_code=code))
            records[code] = (family, condition, seed, d)
        text = json.dumps(dict(cfg, runs=specs), indent=2)+'\n'
        if config_file.exists():
            assert json.loads(config_file.read_text()) == json.loads(text)
        else:
            config_file.write_text(text)
            config_file.chmod(0o600)
    print(f'Locally verified {len(records)} final adapters', flush=True)
    if not args.upload:
        return
    training = modal.Volume.from_name('nlp-4058-output', environment_name='main')
    vol = modal.Volume.from_name('nlp-slides-extra-seeds-v1', environment_name='main', create_if_missing=True)

    def paths_in(volume, prefix, *, recursive=False):
        try:
            return {'/'+x.path.lstrip('/') for x in volume.iterdir(prefix, recursive=recursive)}
        except (modal.exception.NotFoundError, FileNotFoundError):
            return set()

    with ThreadPoolExecutor(max_workers=4) as pool:
        listing = [pool.submit(paths_in, training, f'/runs/{f}', recursive=True)
                   for f in ('qwen', 'llama', 'mistral')]
        existing = pool.submit(paths_in, vol, '/adapters', recursive=True)
        training_files = set().union(*(job.result() for job in listing))
        staged_files = existing.result()

    assets = []
    for code, (family, condition, seed, path) in records.items():
        remote = f'/runs/{family}/{condition}/seed-{seed}/final_adapter'
        if all(f'{remote}/{n}' in training_files for n in NAMES):
            assets.append((code, '/sft-output'+remote, [], seed))
        else:
            remote = '/adapters/'+sha(path/NAMES[1])
            files = [(path/n, remote+'/'+n) for n in NAMES if f'{remote}/{n}' not in staged_files]
            assets.append((code, '/extra'+remote, files, seed))
    assets_to_upload = {target: source for _, _, files, _ in assets for source, target in files}
    print(f'Uploading {len(assets_to_upload)} missing adapter files', flush=True)
    if assets_to_upload:
        with vol.batch_upload(force=False) as batch:
            for target, source in assets_to_upload.items():
                batch.put_file(source, target)
    for seed in (43, 44):
        prefix = f'/seed-{seed}/private'
        private = args.out/f'seed-{seed}'/'private'
        config = private/'configuration.json'
        paths = private/'modal_paths.json'
        paths.write_text(json.dumps({c: path for c, path, _, s in assets if s == seed}, indent=2)+'\n')
        paths.chmod(0o600)
        present = paths_in(vol, prefix)
        with vol.batch_upload(force=False) as batch:
            for spec in (config, paths):
                if prefix+'/'+spec.name in present:
                    raw = b''.join(vol.read_file(prefix+'/'+spec.name))
                    if json.loads(raw) != json.loads(spec.read_text()):
                        raise ValueError(f'Existing remote seed configuration differs: {seed}/{spec.name}')
                else:
                    batch.put_file(spec, prefix+'/'+spec.name)
    print('Both seed specifications staged.', flush=True)


if __name__ == '__main__':
    main()
