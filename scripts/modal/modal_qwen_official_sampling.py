"""Versioned Qwen non-thinking sampling evaluation, independent of greedy artifacts."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import modal

from scripts.modal.modal_slides_eval import data, env, image, models, output, paths_and_adapters, read, save, saved_batches, training

app = modal.App('nlp-qwen-official-sampling-v1')
extra = modal.Volume.from_name('nlp-slides-extra-seeds-v1')
sampling = modal.Volume.from_name('nlp-qwen-official-sampling-v1',create_if_missing=True)
ROOT=Path('/eval-output/frozen-v2')
OUT=Path('/sampling/v1')
CAP=2048
INFERENCE_SEED=20261201
SETTINGS=dict(temperature=.7,top_p=.8,top_k=20,min_p=0.,repetition_penalty=1.,max_tokens=CAP)
SOURCES=('/eval-output/frozen-v2','/extra/seed-43','/extra/seed-44')
MOUNTS={'/sft-input':models.with_mount_options(read_only=True),'/sft-output':training.with_mount_options(read_only=True),
        '/eval-output':output.with_mount_options(read_only=True),'/extra':extra.with_mount_options(read_only=True),'/sampling':sampling}
IMG=image.add_local_python_source('scripts.modal.modal_slides_eval')


def cases():
    all_cases=[]
    config=read(ROOT/'private/configuration.json')
    for s, path in zip((42,43,44),SOURCES,strict=True):
        p=Path(path)
        assert all(v==config[k] for k,v in read(p/'private/configuration.json').items() if k!='runs')
        model, group=paths_and_adapters(p,'qwen')
        assert [x['seed'] for x in group]==[None,s,s,s]
        if s==42:all_cases.append(group[0])
        all_cases.extend(group[1:])
    assert len(all_cases)==len({r['model_code'] for r in all_cases})==10
    return model, config, all_cases


@app.function(image=IMG,volumes=MOUNTS,env=env,cpu=2,memory=4096,timeout=600)
def verify():
    _, _, runs=cases()
    print(f'Verified {len(runs)-1} adapter files/configs and all frozen revisions on CPU.',flush=True)


@app.function(image=IMG,volumes=MOUNTS,env=env,gpu='A100-40GB',cpu=2,memory=12288,
              timeout=10800,startup_timeout=300,max_containers=1,single_use_containers=True,scaledown_window=2,retries=0)
def evaluate(kind):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    assert kind in ('base','adapters')
    old=read(ROOT/'private/qwen/smoke.json')
    gpu=torch.cuda.get_device_name(0)
    if gpu!=old['gpu']:
        raise RuntimeError(f'SAMPLING_GPU_MISMATCH: expected {old["gpu"]}, got {gpu}')
    assert str(torch.__version__)==old['torch'] and str(vllm.__version__)==old['engine']
    dest=OUT/kind;dest.mkdir(parents=True,exist_ok=True)
    progress=dest/'progress.json'
    if progress.is_file() and read(progress)['status']=='complete':
        return read(progress)
    start=time.monotonic(); done=0; phase='verify'
    expected=700 if kind=='base' else 6300
    try:
        model, config, runs=cases()
        chosen=runs[:1] if kind=='base' else runs[1:]
        llm=LLM(model=str(model),dtype='bfloat16',max_model_len=4096,gpu_memory_utilization=.88,
                max_num_seqs=48,max_num_batched_tokens=8192,enable_lora=True,max_loras=1,max_cpu_loras=3,
                max_lora_rank=16,enable_prefix_caching=False,generation_config='vllm',seed=42)
        _, rows, tokens=data(ROOT,'qwen',llm.get_tokenizer())
        assert len(rows)==len(tokens)==700 and max(map(len,tokens))+CAP<=config['max_model_len']
        sha=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
        assert sha==read(ROOT/'private/cpu_preflight.json')['qwen']['prompt_token_ids_sha256']
        stop=read(model/'generation_config.json')['eos_token_id'];assert stop==old['stop_token_ids']
        method=dict(gpu=gpu,engine=str(vllm.__version__),torch=str(torch.__version__),dtype='bfloat16',
                    dataset_hashes=config['eval_hashes'],prompt_sha256=sha,model_revision=config['base_models']['qwen'][1],
                    enable_thinking=False,stop_ids=stop,sampling=SETTINGS,
                    inference_seed_rule=f'{INFERENCE_SEED} + frozen prompt index, paired across model instances',
                    models=[{k:r.get(k) for k in ('model_code','condition','seed','adapter_sha256','adapter_config_sha256')} for r in chosen],
                    lora_strategy='dedicated no-adapter engine' if kind=='base' else 'only requested adapter registered at any time')
        spec=dest/'method.json'
        if spec.exists():assert read(spec)==method
        else:save(spec,method);sampling.commit()

        def get(indices,req,params):
            outputs=llm.generate([{'prompt_token_ids':tokens[i]} for i in indices],params,
                                 lora_request=req,use_tqdm=False)
            for i,x in zip(indices,outputs,strict=True):
                assert list(x.prompt_token_ids)==tokens[i]
                if x.lora_request is not None:
                    assert req is not None and x.lora_request.lora_int_id==req.lora_int_id
            return [x.outputs[0] for x in outputs]

        def signature(xs):
            assert all(r.logprobs and r.logprobs[0] for r in xs)
            return [{t:round(v.logprob,5) for t,v in r.logprobs[0].items()} for r in xs]

        probes=[0,23,100,165,200,249,303,449,500,651]
        debug=SamplingParams(temperature=0,max_tokens=8,logprobs=5,stop_token_ids=stop)
        assert not llm.llm_engine.list_loras()
        baseline=signature(get(probes,None,debug)); distinct=[]
        done=sum(len(saved_batches(dest,r['model_code'],700)) for r in chosen)
        for slot,r in enumerate(chosen,2):
            code=r['model_code']; previous=saved_batches(dest,code,700)
            assert all(x['item_id']==rows[i]['item_id'] and x['inference_seed']==INFERENCE_SEED+i for i,x in previous.items())
            if len(previous)==700:continue
            phase=f'routing-{code}'
            assert not llm.llm_engine.list_loras()
            req=LoRARequest(code,slot,r['path']) if kind=='adapters' else None
            if req:
                assert llm.llm_engine.add_lora(req) and set(llm.llm_engine.list_loras())=={slot}
                sig=signature(get(probes,req,debug));assert sig!=baseline and sig not in distinct
                distinct.append(sig)
            phase=f'generate-{code}'
            for begin in range(0,700,48):
                idx=list(range(begin,min(begin+48,700)))
                have=sum(i in previous for i in idx)
                if have==len(idx):continue
                assert not have, 'Refusing partial batches; preserve original batch composition on resume'
                assert set(llm.llm_engine.list_loras())==({slot} if req else set())
                params=[SamplingParams(**SETTINGS,stop_token_ids=stop,seed=INFERENCE_SEED+i) for i in idx]
                shard=[]
                for i,x in zip(idx,get(idx,req,params),strict=True):
                    response=x.text; ts=list(x.token_ids)
                    assert response.strip() and '<think>' not in response and '</think>' not in response
                    assert 0<len(ts)<=CAP and x.finish_reason in ('stop','length')
                    shard.append(dict(index=i,item_id=rows[i]['item_id'],model_code=code,response=response,
                                      input_tokens=len(tokens[i]),output_tokens=len(ts),truncated=int(len(ts)==CAP),
                                      finish_reason=x.finish_reason,stop_reason=x.stop_reason,inference_seed=INFERENCE_SEED+i,
                                      generated_token_ids=ts))
                f=dest/f'{code}-{begin:04}.jsonl'; tmp=f.with_suffix('.tmp');assert not f.exists()
                tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in shard));tmp.replace(f)
                done+=len(shard);state=dict(kind=kind,status='running',done=done,expected=expected,failed=0,
                                            elapsed_seconds=time.monotonic()-start)
                save(progress,state);sampling.commit();print(json.dumps(state),flush=True)
            if req:assert llm.llm_engine.remove_lora(slot)
        counts=Counter(x['finish_reason'] for r in chosen for x in saved_batches(dest,r['model_code'],700).values())
        assert sum(counts.values())==done==expected
        state=dict(kind=kind,status='complete',done=done,expected=expected,failed=0,finish_counts=dict(counts),
                   elapsed_seconds=time.monotonic()-start)
        save(progress,state);sampling.commit();return state
    except Exception as e:
        save(progress,dict(kind=kind,status='failed',done=done,expected=expected,failed=1,phase=phase,error=repr(e)))
        sampling.commit();raise


@app.function(image=modal.Image.debian_slim(python_version='3.12').add_local_python_source('scripts.modal.modal_slides_eval'),
              cpu=.5,memory=512,timeout=21600,max_containers=1)
def controller():
    verify.remote()
    for kind in ('base','adapters'):
        for attempt in range(4):
            try:
                print(json.dumps(evaluate.remote(kind)),flush=True);break
            except RuntimeError as e:
                if 'SAMPLING_GPU_MISMATCH' not in str(e) or attempt==3:raise
                print(f'{kind}: retrying hardware assignment: {e}',flush=True)


@app.local_entrypoint()
def run():
    controller.remote()
