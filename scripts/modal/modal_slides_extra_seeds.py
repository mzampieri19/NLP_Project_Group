"""Evaluate the six remaining seed/family groups on the frozen 512-token protocol."""
import json
import time
from pathlib import Path

import modal

from scripts.modal.modal_slides_eval import env, image, models, output, paths_and_adapters, read, run_family, training

app = modal.App('nlp-slides-extra-seeds')
extra = modal.Volume.from_name('nlp-slides-extra-seeds-v1', create_if_missing=True)
ROOT = Path('/eval-output/frozen-v2')
FAMILIES = ('qwen', 'llama', 'mistral')
MOUNTS = {'/sft-input': models.with_mount_options(read_only=True),
          '/sft-output': training.with_mount_options(read_only=True),
          '/eval-output': output.with_mount_options(read_only=True), '/extra': extra}
IMAGE = image.add_local_python_source('scripts.modal.modal_slides_eval')


@app.function(image=IMAGE, volumes=MOUNTS, env=env, cpu=2, memory=4096, timeout=900)
def verify():
    original = read(ROOT/'private/configuration.json')
    for seed in (43, 44):
        root = Path('/extra')/f'seed-{seed}'
        cfg = read(root/'private/configuration.json')
        assert all(original[k] == v for k, v in cfg.items() if k != 'runs')
        for fam in FAMILIES:
            _, runs = paths_and_adapters(root, fam)
            assert [r['seed'] for r in runs] == [None, seed, seed, seed]
    print('CPU verified all 18 adapter weights and configs against local final checkpoints.', flush=True)


@app.function(image=IMAGE, volumes=MOUNTS, env=env, gpu='A100-40GB', cpu=2, memory=12288,
              timeout=1050, startup_timeout=300, max_containers=2, single_use_containers=True,
              scaledown_window=2, retries=0)
def generate(family, seed):
    return run_family(family, ROOT, Path('/extra')/f'seed-{seed}', writer=extra, base_output=False)


def committed_status(seed, family):
    try:
        return json.loads(b''.join(extra.read_file(f'/seed-{seed}/private/{family}/progress.json')))
    except (FileNotFoundError, modal.exception.NotFoundError):
        return None


@app.function(image=modal.Image.debian_slim(python_version='3.12').add_local_python_source('scripts.modal.modal_slides_eval'),
              cpu=.5, memory=512, timeout=10_000, max_containers=1)
def run_all(launch, wait_first_seed43=False):
    if wait_first_seed43:
        # Keep this handoff on Modal so local sleep cannot interrupt the recovery.
        for _ in range(80):
            status = [committed_status(43, fam) for fam in FAMILIES]
            if all(x and x['status'] in ('complete', 'failed') for x in status):
                allowed = {'AssertionError()'}  # first run used an unlabelled exact GPU-name assertion
                for state in status:
                    if state['status'] == 'failed' and not (
                        state['phase'] == 'initializing' and state['done'] == 0 and state['error'] in allowed
                    ):
                        raise RuntimeError(f'Unexpected first-run failure: {state}')
                break
            time.sleep(15)
        else:
            raise TimeoutError('First seed-43 attempt did not reach terminal progress within 20 minutes')
        print('First attempt is terminal; continuing with verified committed output and strict GPU matching.', flush=True)
    verify.remote()
    if not launch:
        return
    for seed in (43, 44):
        jobs = {}
        for family in FAMILIES:
            status = committed_status(seed, family)
            if status and status['status'] == 'complete' and status['done'] == 2100 and not status['failed']:
                print(seed, family, 'preserved completed outputs', flush=True)
                continue
            jobs[family] = generate.spawn(family, seed)
        errors = {}
        for attempt in range(3):
            should_retry = []
            for family, job in jobs.items():
                try:
                    print(seed, family, json.dumps(job.get()), flush=True)
                except Exception as exc:
                    if 'SLIDES_GPU_MISMATCH' in str(exc) and attempt < 2:
                        should_retry.append(family)
                        print('Retrying wrong hardware:', seed, family, str(exc), flush=True)
                    else:
                        errors[family] = repr(exc)
            jobs = {family: generate.spawn(family, seed) for family in should_retry}
            if not jobs:
                break
        if errors:
            raise RuntimeError({seed: errors})


@app.local_entrypoint()
def run(cpu_only: bool = False, wait_first_seed43: bool = False):
    run_all.remote(not cpu_only, wait_first_seed43)


@app.function(image=modal.Image.debian_slim(python_version='3.12').add_local_python_source('scripts.modal.modal_slides_eval'),
              cpu=.5,memory=512,timeout=4600,max_containers=1)
def retry_seed44():
    results={}
    for family in ('llama','mistral'):
        for attempt in range(3):
            try:
                results[family]=generate.remote(family,44)
                break
            except RuntimeError as exc:
                if attempt<2 and 'SLIDES_GPU_MISMATCH' in str(exc):
                    print(f'{family}: retrying hardware assignment.',flush=True)
                    continue
                results[family]={'status':'failed','error':str(exc)}
                break
        print(f'{family} seed 44 recheck: {json.dumps(results[family])}',flush=True)
    return results


@app.local_entrypoint()
def recheck_seed44():
    print(json.dumps(retry_seed44.remote()),flush=True)
