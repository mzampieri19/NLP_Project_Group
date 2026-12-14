"""Generate the 2048-cap Base control in an engine that never loads any adapter."""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import modal

from scripts.modal.modal_slides_eval import data, env, image, models, paths_and_adapters, read, save, saved_batches, training

app = modal.App('nlp-qwen-clean-base-cap2048')
frozen = modal.Volume.from_name('nlp-slides-eval-v1')
output = modal.Volume.from_name('nlp-qwen-core-cap2048-v1')
ROOT = Path('/eval-output/frozen-v2')
OUT = Path('/sensitivity/clean-base-cap2048-v1')


@app.function(image=image.add_local_python_source('scripts.modal.modal_slides_eval'),
              volumes={'/sft-input':models.with_mount_options(read_only=True),
                       '/sft-output':training.with_mount_options(read_only=True),
                       '/eval-output':frozen.with_mount_options(read_only=True), '/sensitivity':output},
              env=env,gpu='A100-40GB',cpu=2,memory=12288,timeout=1080,startup_timeout=300,
              max_containers=1,single_use_containers=True,scaledown_window=2,retries=0)
def clean_base():
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    start=time.monotonic(); OUT.mkdir(parents=True,exist_ok=True)
    report=OUT/'progress.json'; done=0
    try:
        model,selected=paths_and_adapters(ROOT,'qwen'); old=read(ROOT/'private/qwen/smoke.json')
        code=next(x['model_code'] for x in selected if x['condition']=='base')
        gpu=torch.cuda.get_device_name(0)
        if gpu!=old['gpu']:raise RuntimeError(f'GPU differs: {gpu}')
        assert torch.__version__==old['torch'] and vllm.__version__==old['engine']
        llm=LLM(model=str(model),dtype='bfloat16',max_model_len=4096,
                gpu_memory_utilization=.88,max_num_seqs=48,max_num_batched_tokens=8192,
                enable_lora=True,max_loras=1,max_cpu_loras=3,max_lora_rank=16,
                enable_prefix_caching=False,generation_config='vllm',seed=42)
        tok=llm.get_tokenizer(); config,rows,tokens=data(ROOT,'qwen',tok)
        sha=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
        assert sha==read(ROOT/'private/cpu_preflight.json')['qwen']['prompt_token_ids_sha256']
        assert len(rows)==700 and max(map(len,tokens))+2048<=4096
        stop=read(model/'generation_config.json')['eos_token_id'];assert stop==old['stop_token_ids']
        params=SamplingParams(temperature=0,max_tokens=2048,stop_token_ids=stop)
        def generate(indices, sampling):
            assert not llm.llm_engine.list_loras()
            out=llm.generate([{'prompt_token_ids':tokens[i]} for i in indices],sampling,use_tqdm=False)
            for i,o in zip(indices,out,strict=True):
                assert list(o.prompt_token_ids)==tokens[i] and o.lora_request is None
            return [o.outputs[0] for o in out]
        probes=[0,23,100,165,200,249,303,449,500,651]
        generate(probes,SamplingParams(temperature=0,max_tokens=8,stop_token_ids=stop))
        spec=dict(gpu=gpu,torch=torch.__version__,engine=vllm.__version__,prompt_fingerprint=sha,
                  never_loaded_an_adapter=True,max_new_tokens=2048,stop_token_ids=stop,
                  init_seconds=time.monotonic()-start,eval_hashes=config['eval_hashes'])
        save(OUT/'run_spec.json',spec);output.commit()
        seen=saved_batches(OUT,code,700);done=len(seen)
        for begin in range(0,700,48):
            ix=[i for i in range(begin,min(begin+48,700)) if i not in seen]
            if not ix:continue
            batch=[]
            for i,o in zip(ix,generate(ix,params),strict=True):
                if not o.text.strip():o=generate([i],params)[0]
                ts=list(o.token_ids);n=len(ts)
                assert o.text.strip() and o.finish_reason in {'stop','length'} and 0<n<=2048
                assert '<think>' not in o.text and '</think>' not in o.text
                prefix=tok.decode(ts[:512],skip_special_tokens=True) if n>512 else o.text
                batch.append(dict(index=i,item_id=rows[i]['item_id'],model_code=code,response=o.text,
                                  input_tokens=len(tokens[i]),output_tokens=n,finish_reason=o.finish_reason,
                                  reached_cap=int(n==2048),prefix_512=prefix,output_token_ids=ts,stop_reason=o.stop_reason))
            dst=OUT/f'{code}-{ix[0]:04}.jsonl'; tmp=dst.with_suffix('.tmp'); assert not dst.exists()
            tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in batch));tmp.replace(dst)
            done+=len(batch); save(report,dict(status='running',done=done,expected=700,elapsed_seconds=time.monotonic()-start));output.commit()
            print(f'Isolated Base: {done}/700',flush=True)
        assert done==700
        rows=saved_batches(OUT,code,700); summary=dict(status='complete',done=done,expected=700,failed=0,elapsed_seconds=time.monotonic()-start,finish_counts=dict(Counter(r['finish_reason'] for r in rows.values())))
        save(report,summary);output.commit();return summary
    except Exception as exc:
        save(report,dict(status='failed',done=done,expected=700,error=repr(exc)));output.commit();raise


@app.local_entrypoint()
def run():
    print(clean_base.remote())
