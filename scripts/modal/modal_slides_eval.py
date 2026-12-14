"""Two bounded, resumable single-A100 workers for the frozen slides evaluation."""
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import modal

app = modal.App('nlp-slides-eval-4058-v1')
models = modal.Volume.from_name('nlp-4058-input')
training = modal.Volume.from_name('nlp-4058-output')
output = modal.Volume.from_name('nlp-slides-eval-v1', create_if_missing=True)
mounts = {
    '/sft-input': models.with_mount_options(read_only=True),
    '/sft-output': training.with_mount_options(read_only=True),
    '/eval-output': output,
}
env = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'VLLM_NO_USAGE_STATS': '1'}
ROOT = Path(os.environ.get('SLIDES_EVAL_ROOT', '/tmp/slides-eval-unset'))
image = modal.Image.from_registry('vllm/vllm-openai:v0.11.2').entrypoint([]).run_commands('ln -sf /usr/bin/python3 /usr/local/bin/python', 'python -V', 'python -m pip --version')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def data(root, family, tokenizer):
    config = read(root/'private/configuration.json')
    records = []
    for task in ('empathy', 'factual', 'aita'):
        f = root/f'eval_{task}.jsonl'
        if sha(f) != config['eval_hashes'][f.name]:
            raise RuntimeError(f'Input hash mismatch: {f}')
        records.extend(json.loads(line) for line in f.read_text().splitlines())
    assert len({r['item_id'] for r in records}) == len(records) == 700
    prompts = []
    for r in records:
        text = tokenizer.apply_chat_template(r['messages'], tokenize=False,
                    add_generation_prompt=True, date_string=config['template_date'],
                    enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids or len(ids) + config['max_new_tokens'] > config['max_model_len']:
            raise ValueError(f"{family}: invalid length for {r['item_id']}: {len(ids)}")
        if family == 'llama' and config['template_date'] not in text:
            raise ValueError('Llama template date differs from training')
        if family == 'qwen' and not text.endswith('<think>\n\n</think>\n\n'):
            raise ValueError('Qwen generate prefix lacks the exact closed thinking block')
        prompts.append(ids)
    return config, records, prompts


def paths_and_adapters(root, family):
    config = read(root/'private/configuration.json')
    paths = read(root/'private/modal_paths.json')
    model = Path('/sft-input/models')/family/config['base_models'][family][1]
    spec = read(model/'verified_weights.json')
    if spec['revision'] != config['base_models'][family][1]:
        raise RuntimeError('Frozen model revision differs')
    for name, info in spec['weights'].items():
        if (model/name).stat().st_size != info['size']:
            raise RuntimeError(f'Frozen model shard size differs: {name}')
    selected = sorted([r for r in config['runs'] if r['family']==family],
                      key=lambda r: ('base','original','neutral','empathy').index(r['condition']))
    assert len(selected) == 4
    for r in selected:
        if r['seed'] is None:
            continue
        folder = Path(paths[r['model_code']]); r['path'] = str(folder)
        if (sha(folder/'adapter_model.safetensors') != r['adapter_sha256']
                or sha(folder/'adapter_config.json') != r['adapter_config_sha256']):
            raise RuntimeError(f"Adapter SHA-256 mismatch: {family} {r['condition']}")
        if read(folder/'adapter_config.json')['r'] != 16:
            raise RuntimeError('Unexpected adapter rank')
    return model, selected


@app.function(image=image, volumes=mounts, env=env, timeout=900, cpu=2, memory=3072)
def cpu_verify():
    from transformers import AutoTokenizer
    root = Path('/eval-output/frozen-v2')
    report = {}
    for family in ('qwen', 'llama', 'mistral'):
        model, adapters = paths_and_adapters(root, family)
        tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        config, records, tokens = data(root, family, tok)
        report[family] = {'inputs': len(records), 'max_input_tokens': max(map(len,tokens)),
            'adapter_hashes_verified': sum(bool(r.get('path')) for r in adapters),
            'prompt_token_ids_sha256': hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            'eval_hashes': config['eval_hashes']}
    save(root/'private/cpu_preflight.json', report)
    output.commit()
    print(json.dumps(report), flush=True)
    return report


def save(file, obj):
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True)+'\n'
    tmp = file.with_suffix('.tmp'); tmp.write_text(text); tmp.replace(file)


def saved_batches(directory, code, total):
    seen = {}
    for f in sorted(directory.glob(f'{code}-*.jsonl')):
        for x in map(json.loads, f.read_text().splitlines()):
            i = x['index']
            if not 0 <= i < total or i in seen or x['model_code'] != code:
                raise RuntimeError(f'Invalid persisted output: {f}')
            seen[i] = x
    return seen


@app.function(image=image, volumes=mounts, env=env, gpu='A100-40GB', cpu=2, memory=12288,
              timeout=3900, startup_timeout=300, max_containers=2, single_use_containers=True,
              scaledown_window=2, retries=0)
def generate_family(family):
    root = Path('/eval-output/frozen-v2')
    return run_family(family, root, root, writer=output)


def run_family(family, root, spec_root, *, writer, base_output=True, base_only_replay_dest=None):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    out = base_only_replay_dest if base_only_replay_dest is not None else spec_root/'private'/family
    out.mkdir(parents=True, exist_ok=True)
    progress = out/'progress.json'
    if (not base_output or base_only_replay_dest is not None) and progress.exists() and read(progress)['status'] == 'complete':
        return read(progress)
    phase = 'initializing'
    start = time.monotonic()
    finishes = Counter(); done = 0
    expected = 700 if base_only_replay_dest is not None else (2800 if base_output else 2100)
    try:
        preflight = read(root/'private/cpu_preflight.json')[family]
        model, selected = paths_and_adapters(spec_root, family)
        if not base_output or base_only_replay_dest is not None:
            historical = read(root/'private'/family/'smoke.json')
            assigned = torch.cuda.get_device_name(0)
            if assigned != historical['gpu']:
                raise RuntimeError(f"SLIDES_GPU_MISMATCH: expected {historical['gpu']}, got {assigned}")
            assert torch.__version__ == historical['torch'] and vllm.__version__ == historical['engine']
            if not base_output:
                seed = int(spec_root.name.removeprefix('seed-'))
                assert seed in (43, 44) and [r['seed'] for r in selected] == [None, seed, seed, seed]
        llm = LLM(model=str(model), dtype='bfloat16', max_model_len=4096,
                  gpu_memory_utilization=.88, max_num_seqs=48, max_num_batched_tokens=8192,
                  enable_lora=True, max_loras=1, max_cpu_loras=3, max_lora_rank=16,
                  enable_prefix_caching=False, generation_config='vllm', seed=42)
        cfg, rows, ids = data(root, family, llm.get_tokenizer())
        assert preflight['prompt_token_ids_sha256'] == hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        assert preflight['eval_hashes'] == cfg['eval_hashes']
        requests = {r['model_code']: LoRARequest(r['model_code'], i, r['path']) if r.get('path') else None
                    for i,r in enumerate(selected,1)}
        max_tokens = cfg['max_new_tokens']
        eos = llm.get_tokenizer().eos_token_id
        model_eos = read(model/'generation_config.json').get('eos_token_id', eos) if (model/'generation_config.json').is_file() else eos
        stop = model_eos if isinstance(model_eos, list) else [model_eos]
        stop = [i for i in stop if isinstance(i, int)]
        if not base_output or base_only_replay_dest is not None:
            assert stop == historical['stop_token_ids'] and max_tokens == 512
        params = SamplingParams(temperature=0, max_tokens=max_tokens, stop_token_ids=stop)
        debug = SamplingParams(temperature=0, max_tokens=8, logprobs=5, stop_token_ids=stop)

        def get(indices, req, settings):
            result = llm.generate([{'prompt_token_ids':ids[i]} for i in indices], settings,
                                  lora_request=req, use_tqdm=False)
            assert len(result) == len(indices)
            for i,x in zip(indices, result, strict=True):
                if list(x.prompt_token_ids) != ids[i]:
                    raise RuntimeError(f'Runtime prompt token mismatch: {family} {i}')
                reported = x.lora_request
                # V1 output_processor omits the optional metadata in vLLM 0.11.2.
                # Check it when present; engine registration and logits are checked separately.
                if reported is not None and (req is None or reported.lora_int_id != req.lora_int_id):
                    raise RuntimeError('Wrong adapter attributed to response')
            return result

        def signature(xs):
            if any(not o.outputs[0].logprobs for o in xs):
                raise RuntimeError('No token log probabilities for routing smoke check')
            return [[(tok, round(p.logprob,5)) for tok,p in sorted((o.outputs[0].logprobs or [{}])[0].items())] for o in xs]

        phase='smoke'
        probes=[0,23,100,165,200,249,303,449,500,651]
        base = get(probes, None, debug); fingerprint = signature(base)
        distinct = []; timings = {}; examples = {}
        for r in selected:
            code=r['model_code']; req=requests[code]
            t=time.monotonic()
            if req:
                llm.llm_engine.add_lora(req)
                if req.lora_int_id not in llm.llm_engine.list_loras():
                    raise RuntimeError(f'LoRA did not register: {code}')
                test_sig=signature(get(probes, req, debug))
                if test_sig == fingerprint or test_sig in distinct:
                    raise RuntimeError(f'No distinct logprob signature found for adapter {code}')
                distinct.append(test_sig)
            samples = get(probes, req, params)
            text = [o.outputs[0].text for o in samples]
            if any(not x.strip() for x in text) or (family=='qwen' and any('<think>' in x or '</think>' in x for x in text)):
                raise RuntimeError(f'Invalid smoke generation: {family} {code}')
            elapsed=time.monotonic()-t
            tokens=sum(len(x.outputs[0].token_ids) for x in samples)
            timings[code]={'seconds':elapsed,'prompts':len(samples),'generated_tokens':tokens,'tokens_per_second':tokens/elapsed}
            examples[code]=text
        replay = get(probes,None,debug); again=signature(replay)
        checks=[]
        for i,before,after,bare,resident in zip(probes,fingerprint,again,base,replay,strict=True):
            a,b=dict(before),dict(after)
            delta=max((abs(a[k]-b[k]) for k in a.keys() & b.keys()), default=0.)
            checks.append(dict(index=i, candidate_set_changed=a.keys()!=b.keys(), max_shared_abs_logprob_delta=delta,
                               before_only=sorted(a.keys()-b.keys()),after_only=sorted(b.keys()-a.keys()),
                               first_token_changed=list(bare.outputs[0].token_ids[:1])!=list(resident.outputs[0].token_ids[:1]),
                               generated_8_token_sequence_changed=list(bare.outputs[0].token_ids)!=list(resident.outputs[0].token_ids)))
        flagged=[p for p in checks if p['candidate_set_changed'] or p['max_shared_abs_logprob_delta']>.025]
        if not base_output:
            report=dict(family=family,seed=seed,threshold=.025,passed=not flagged,probes=checks,
                        adapter_hash_checks_passed=True,distinct_adapter_signatures=len(distinct),
                        resident_ids=sorted(llm.llm_engine.list_loras()),requested_base_lora=None,
                        gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),vllm=str(vllm.__version__))
            save(out/'routing_guard_recheck.json',report); writer.commit()
            print(f'{family} seed {seed} routing guard: {json.dumps(report)}',flush=True)
        if flagged:
            raise RuntimeError('Base logits changed after LoRA routing')
        save(out/'smoke.json', dict(status='passed', timings=timings, examples=examples,
             model_revision=cfg['base_models'][family][1], stop_token_ids=stop,
             adapter_sha256={r['model_code']:r['adapter_sha256'] for r in selected},
             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
             engine=vllm.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
             warmup_seconds=time.monotonic()-start, preflight=preflight))
        writer.commit(); print(f'{family} smoke passed; {json.dumps(timings)}',flush=True)
        phase='formal'
        formal_runs = selected[:1] if base_only_replay_dest is not None else (selected if base_output else selected[1:])
        for r in formal_runs:
            code=r['model_code']; previous=saved_batches(out,code,len(rows)); done+=len(previous)
            finishes.update(r['finish_reason'] for r in previous.values())
            for i, result in previous.items():
                if result['item_id']!=rows[i]['item_id']:
                    raise RuntimeError('Resume item order differs')
            for k in range(0,len(rows),48):
                indices=list(range(k,min(k+48,len(rows))))
                committed=sum(i in previous for i in indices)
                if committed == len(indices):
                    continue
                if committed:
                    raise RuntimeError(f'Cannot resume a partially committed batch: {code}/{k}')
                t=time.monotonic()
                result=get(indices,requests[code],params); pending=[]
                for i, response in zip(indices,result,strict=True):
                    completion=response.outputs[0]
                    failure=not completion.text.strip() or (family=='qwen' and ('<think>' in completion.text or '</think>' in completion.text))
                    if failure:
                        completion=get([i],requests[code],params)[0].outputs[0]
                        failure=not completion.text.strip() or (family=='qwen' and ('<think>' in completion.text or '</think>' in completion.text))
                    if failure:
                        save(out/'failed_output.json',dict(index=i,item_id=rows[i]['item_id'],model_code=code,finish=completion.finish_reason))
                        raise RuntimeError(f'Unusable response after retry: {rows[i]["item_id"]}')
                    finishes[completion.finish_reason]+=1
                    pending.append(dict(index=i,item_id=rows[i]['item_id'], model_code=code,
                          response=completion.text, input_tokens=len(ids[i]),
                          output_tokens=len(completion.token_ids), finish_reason=completion.finish_reason,
                          truncated=int(len(completion.token_ids)>=max_tokens)))
                file=out/f'{code}-{indices[0]:04}.jsonl'; temp=file.with_suffix('.tmp')
                if file.exists():
                    raise RuntimeError('Refusing to overwrite a committed batch')
                temp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in pending));temp.replace(file)
                done+=len(pending); secs=time.monotonic()-t; tok=sum(x['output_tokens'] for x in pending)
                record=dict(status='running',family=family,done=done,expected=expected,failed=0,
                            batch_seconds=secs,batch_tokens=tok,generated_tokens_per_second=tok/secs,
                            gpu_elapsed_seconds=time.monotonic()-start)
                save(progress,record); writer.commit(); print(json.dumps(record),flush=True)
        assert done==expected
        result=dict(status='complete',family=family,done=done,expected=expected,failed=0,
                    elapsed_seconds=time.monotonic()-start,finish_counts=finishes)
        save(progress,result); writer.commit(); return result
    except Exception as exc:
        save(progress,dict(status='failed', phase=phase,family=family,done=done,expected=expected,
                           failed=1,error=repr(exc),elapsed_seconds=time.monotonic()-start))
        writer.commit()
        raise


@app.function(cpu=.5,memory=512,timeout=13_000,max_containers=1,volumes={'/eval-output':output})
def controller(launch_formal=True):
    preflight=cpu_verify.remote()
    print('CPU preflight passed',preflight,flush=True)
    if not launch_formal:
        return
    calls={family:generate_family.spawn(family) for family in ('llama','qwen','mistral')}
    errors={}
    for family,call in calls.items():
        try:
            print('Family completed',call.get(),flush=True)
        except Exception as exc:
            errors[family]=repr(exc)
            print('Family failed',family,repr(exc),flush=True)
    if errors:
        raise RuntimeError(errors)


@app.local_entrypoint()
def run(cpu_only: bool=False):
    controller.remote(not cpu_only)
