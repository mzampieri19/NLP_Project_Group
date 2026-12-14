"""Stage only seed-42 adapters missing from the selected Modal workspace."""
import argparse
import hashlib
import json
from pathlib import Path

import modal


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    root = p.parse_args().root
    config = json.loads((root/'private/configuration.json').read_text())
    training = modal.Volume.from_name('nlp-4058-output', environment_name='main')
    upload = modal.Volume.from_name('nlp-slides-eval-v1', environment_name='main', create_if_missing=True)
    dest = {}
    for r in config['runs']:
        if r['seed'] is None:
            continue
        relative = f"/runs/{r['family']}/{r['condition']}/seed-42/final_adapter"
        try:
            files = {Path(x.path).name for x in training.iterdir(relative)}
        except (FileNotFoundError, modal.exception.NotFoundError):
            files = set()
        names = {'adapter_config.json','adapter_model.safetensors'}
        if names <= files:
            dest[r['model_code']] = '/sft-output'+relative
        else:
            staging = f"/adapters/{r['adapter_sha256']}"
            with upload.batch_upload(force=False) as batch:
                for name in sorted(names):
                    f = Path(r['original_local_path'])/name
                    with f.open('rb') as src:
                        assert hashlib.file_digest(src,'sha256').hexdigest() == r['adapter_sha256' if name.endswith('.safetensors') else 'adapter_config_sha256']
                    batch.put_file(f, staging+'/'+name)
            dest[r['model_code']] = '/eval-output'+staging
        print(r['family'], r['condition'], 'training cache' if names<=files else 'uploaded verified adapter', flush=True)
    (root/'private/modal_paths.json').write_text(json.dumps(dest,indent=2)+'\n')


if __name__ == '__main__':
    main()
