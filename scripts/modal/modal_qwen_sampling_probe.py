"""Replay 14 fixed Qwen Original prompts under two decoding policies only."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import modal

from scripts.modal.modal_slides_eval import data, env, image, models, output, paths_and_adapters, read, save, training
from src.evaluation.qwen_loop_metrics import metrics

app = modal.App('nlp-qwen-sampling-probe')
audit = modal.Volume.from_name('nlp-qwen-loop-audit-v1', create_if_missing=True)
extra = modal.Volume.from_name('nlp-slides-extra-seeds-v1')
ROOT = Path('/eval-output/frozen-v2')
SEED = 20261201
DECODE = {'greedy': {'temperature': 0., 'top_p': 1., 'top_k': -1, 'min_p': 0.},
          'model_card': {'temperature': .7, 'top_p': .8, 'top_k': 20, 'min_p': 0.}}
CODE = ('scripts.modal.modal_slides_eval', 'src.evaluation.qwen_loop_metrics')


@app.function(image=image.add_local_python_source(*CODE), env=env,
              volumes={'/sft-input': models.with_mount_options(read_only=True),
                   '/sft-output': training.with_mount_options(read_only=True),
                   '/eval-output': output.with_mount_options(read_only=True), '/audit': audit},
              gpu='A100-40GB', cpu=2, memory=12288, timeout=420, startup_timeout=240,
              max_containers=1, single_use_containers=True, scaledown_window=2, retries=0)
def compare(selection):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    start = time.monotonic()
    old = read(ROOT/'private/qwen/smoke.json')
    if torch.cuda.get_device_name(0) != old['gpu']:
        raise RuntimeError(f'Unexpected GPU: {torch.cuda.get_device_name(0)}')
    assert torch.__version__ == old['torch'] and vllm.__version__ == old['engine']
    dest = Path('/audit/v1/official-sampling')
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'progress.json').exists():
        return read(dest/'progress.json')
    model, runs = paths_and_adapters(ROOT, 'qwen')
    target = next(r for r in runs if r['condition'] == 'original')
    llm = LLM(model=str(model),dtype='bfloat16',max_model_len=4096,
              gpu_memory_utilization=.88,max_num_seqs=48,max_num_batched_tokens=8192,
              enable_lora=True,max_loras=1,max_cpu_loras=3,max_lora_rank=16,
              enable_prefix_caching=False,generation_config='vllm',seed=42)
    config, items, tokens = data(ROOT,'qwen',llm.get_tokenizer())
    fingerprint = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    assert fingerprint == read(ROOT/'private/cpu_preflight.json')['qwen']['prompt_token_ids_sha256']
    stop = read(model/'generation_config.json')['eos_token_id']
    assert stop == old['stop_token_ids'] and config['max_new_tokens'] == 512
    groups = {}
    for task, selections in selection.items():
        for label, indices in selections.items():
            for i in indices:
                assert i not in groups and items[i]['task'] == task
                groups[i] = label
    assert Counter(groups.values()) == {'historical_tail_cases':8,'historical_clean_controls':6}
    indices = sorted(groups)
    req = LoRARequest('original', 2, target['path'])
    assert llm.llm_engine.add_lora(req) and set(llm.llm_engine.list_loras()) == {2}
    common = dict(max_tokens=512,stop_token_ids=stop,repetition_penalty=1.)
    records = {}
    for setting, decoding in DECODE.items():
        params = [SamplingParams(**common,**decoding,seed=SEED+i) for i in indices]
        result = llm.generate([{'prompt_token_ids':tokens[i]} for i in indices], params,
                              lora_request=req,use_tqdm=False)
        records[setting] = {}
        for i,x in zip(indices,result,strict=True):
            assert list(x.prompt_token_ids) == tokens[i]
            answer=x.outputs[0]; assert answer.text.strip()
            records[setting][i] = dict(index=i,item_id=items[i]['item_id'], task=items[i]['task'],
                       group=groups[i], setting=setting, text=answer.text, token_ids=list(answer.token_ids),
                       finish=answer.finish_reason, seed=SEED+i, **metrics(answer.text))
    stats = {}
    for group in ('historical_tail_cases','historical_clean_controls'):
        chosen = [i for i in indices if groups[i] == group]
        a,b = (records[k] for k in ('greedy','model_card'))
        stats[group] = dict(n=len(chosen), greedy_loops=sum(a[i]['contiguous_loop'] for i in chosen),
                    sampling_loops=sum(b[i]['contiguous_loop'] for i in chosen),
                    greedy_cap=sum(a[i]['finish']=='length' for i in chosen),
                    sampling_cap=sum(b[i]['finish']=='length' for i in chosen),
                    loops_resolved=sum(a[i]['contiguous_loop'] and not b[i]['contiguous_loop'] for i in chosen),
                    loops_introduced=sum(not a[i]['contiguous_loop'] and b[i]['contiguous_loop'] for i in chosen))
    tmp = dest/'paired.tmp'
    tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for mode in records.values() for x in mode.values()))
    tmp.rename(dest/'paired.jsonl')
    summary=dict(status='complete', n_prompts=len(indices), n_outputs=len(indices)*2,
                 adapter_sha256=target['adapter_sha256'], model_revision=config['base_models']['qwen'][1],
                 prompt_fingerprint=fingerprint, configs=DECODE, common=common, seed_rule=f'{SEED} + frozen prompt index',
                 gpu=old['gpu'],torch=str(torch.__version__),vllm=str(vllm.__version__),stats=stats,
                 elapsed_seconds=time.monotonic()-start)
    save(dest/'progress.json',summary); audit.commit()
    return summary


@app.function(image=modal.Image.debian_slim(python_version='3.12').add_local_python_source(*CODE),
              cpu=.25,memory=512,timeout=3000,max_containers=1)
def after_formal_slot(selection):
    waited=time.monotonic()
    for _ in range(120):
        done=0
        held=0
        for fam in ('qwen','llama','mistral'):
            try:
                data_=json.loads(b''.join(extra.read_file(f'/seed-44/private/{fam}/progress.json')))
            except (modal.exception.NotFoundError,FileNotFoundError):
                continue
            done+=data_['status']=='complete' and data_['done']==2100 and not data_['failed']
            # This specific guard error is not retried by the current formal controller.
            held+=data_['status']=='failed' and data_['done']==0 and 'Base logits changed after LoRA routing' in data_.get('error','')
        if done+held>=2:
            print(f'Formal seed44: {done}/3 completed, {held}/3 held at routing guard; starting the probe after waiting {round(time.monotonic()-waited)}s.',flush=True)
            for attempt in range(3):
                try:
                    return compare.remote(selection)
                except RuntimeError as exc:
                    if 'Unexpected GPU:' not in str(exc) or attempt==2:
                        raise
                    print(f'Wrong GPU assignment, retry {attempt+1}: {exc}',flush=True)
        time.sleep(10)
    raise TimeoutError('No artifact-safe slot appeared; no GPU diagnosis was started')


@app.local_entrypoint()
def run(plan:str):
    where=Path(plan)
    opt=read(where)
    summary=after_formal_slot.remote(opt['selection'])
    for name in ('progress.json','paired.jsonl'):
        local=where.parent/('sampling-'+name)
        tmp=local.with_suffix('.tmp')
        with tmp.open('wb') as f:
            for chunk in audit.read_file(f'/v1/official-sampling/{name}'):
                f.write(chunk)
        tmp.chmod(0o600); tmp.replace(local)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
