"""Separate 2048-token Qwen core sensitivity run; leave the 512-token run read-only."""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import modal

from scripts.modal.modal_slides_eval import data, env, paths_and_adapters, read, save, saved_batches
from scripts.modal.modal_slides_eval import image, models, training

app = modal.App('nlp-qwen-core-cap2048-v1')
frozen = modal.Volume.from_name('nlp-slides-eval-v1')
output = modal.Volume.from_name('nlp-qwen-core-cap2048-v1', create_if_missing=True)
ROOT = Path('/eval-output/frozen-v2')
OUT = Path('/sensitivity/qwen-core-cap2048-v1')
CAP = 2048


@app.function(
    image=image.add_local_python_source("scripts.modal.modal_slides_eval"),
    volumes={'/sft-input': models.with_mount_options(read_only=True),
             '/sft-output': training.with_mount_options(read_only=True),
             '/eval-output': frozen.with_mount_options(read_only=True),
             '/sensitivity': output},
    env=env, gpu='A100-40GB', cpu=2, memory=12288,
    timeout=1500, startup_timeout=300, max_containers=1, single_use_containers=True,
    scaledown_window=2, retries=0,
)
def evaluate():
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    state = 'verify'
    done = 0
    try:
        model, selected = paths_and_adapters(ROOT, 'qwen')
        old_smoke = read(ROOT/'private/qwen/smoke.json')
        old_preflight = read(ROOT/'private/cpu_preflight.json')['qwen']
        assert old_smoke['status'] == 'passed'
        assert old_smoke['adapter_sha256'] == {r['model_code']:r['adapter_sha256'] for r in selected}
        llm = LLM(model=str(model), dtype='bfloat16', max_model_len=4096,
                  gpu_memory_utilization=.88, max_num_seqs=48, max_num_batched_tokens=8192,
                  enable_lora=True, max_loras=1, max_cpu_loras=3, max_lora_rank=16,
                  enable_prefix_caching=False, generation_config='vllm', seed=42)
        tokenizer = llm.get_tokenizer()
        config, all_rows, all_tokens = data(ROOT, 'qwen', tokenizer)
        assert old_preflight['prompt_token_ids_sha256'] == hashlib.sha256(json.dumps(all_tokens).encode()).hexdigest()
        assert old_preflight['eval_hashes'] == config['eval_hashes'] and config['max_new_tokens'] == 512
        rows, ids = all_rows, all_tokens
        assert len(rows) == len(ids) == 700 and max(map(len, ids)) + CAP <= config['max_model_len']
        assert vllm.__version__ == old_smoke['engine'] and torch.__version__ == old_smoke['torch']
        assert torch.cuda.get_device_name(0) == old_smoke['gpu']
        stop = read(model/'generation_config.json')['eos_token_id']
        assert stop == old_smoke['stop_token_ids']
        requests = {r['model_code']:LoRARequest(r['model_code'], i, r['path']) if r.get('path') else None
                    for i, r in enumerate(selected, 1)}
        params = SamplingParams(temperature=0, max_tokens=CAP, stop_token_ids=stop)
        debug = SamplingParams(temperature=0, max_tokens=8, logprobs=5, stop_token_ids=stop)

        def get(indices, req, settings):
            result = llm.generate([{'prompt_token_ids':ids[i]} for i in indices], settings,
                                  lora_request=req, use_tqdm=False)
            assert len(result) == len(indices)
            for i, row in zip(indices, result, strict=True):
                assert list(row.prompt_token_ids) == ids[i]
                if row.lora_request is not None:
                    assert req is not None and row.lora_request.lora_int_id == req.lora_int_id
            return [r.outputs[0] for r in result]

        def fingerprint(items):
            assert all(r.logprobs and r.logprobs[0] for r in items)
            return [dict((k, round(v.logprob, 5)) for k,v in r.logprobs[0].items()) for r in items]

        state = 'smoke'
        probes = [0,23,100,165,200,249,303,449,500,651]
        baseline = fingerprint(get(probes, None, debug)); distinct = []
        for req in requests.values():
            if req is not None:
                llm.llm_engine.add_lora(req)
                assert req.lora_int_id in llm.llm_engine.list_loras()
                fp = fingerprint(get(probes, req, debug))
                assert fp != baseline and fp not in distinct
                distinct.append(fp)
        # Explicitly remove all resident LoRAs before the base replay and formal Base.
        for active in list(llm.llm_engine.list_loras()):
            assert llm.llm_engine.remove_lora(active)
        assert not llm.llm_engine.list_loras()
        replay = fingerprint(get(probes, None, debug))
        for probe, (a, b) in enumerate(zip(baseline, replay, strict=True)):
            if a.keys()!=b.keys() or any(abs(a[k]-b[k])>.025 for k in a.keys() & b.keys()):
                max_delta=max((abs(a[k]-b[k]) for k in a.keys() & b.keys()), default=0)
                raise RuntimeError(f'Base replay mismatch after explicit LoRA eviction: {probe=}, {max_delta=}')
        spec = dict(status='passed', model_revision=config['base_models']['qwen'][1], dtype='bfloat16',
                    temperature=0, max_new_tokens=CAP, stop_token_ids=stop, engine=vllm.__version__,
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(0), enable_thinking=False,
                    eval_hashes=config['eval_hashes'],
                    frozen_all_prompt_token_ids_sha256=old_preflight['prompt_token_ids_sha256'],
                    adapter_sha256=old_smoke['adapter_sha256'], max_input_tokens=max(map(len, ids)),
                    initialization_seconds=time.monotonic()-start)
        if (OUT/'run_spec.json').exists():
            prev = read(OUT/'run_spec.json')
            assert all(prev[k]==v for k,v in spec.items() if k!='initialization_seconds')
        else:
            save(OUT/'run_spec.json', spec)
        output.commit()
        print('Same frozen prompt tokens, revisions, CUDA software and adapter hashes verified.', flush=True)
        state = 'generate'
        for r in selected:
            code = r['model_code']; req = requests[code]
            if req is not None:
                llm.llm_engine.add_lora(req)
                assert req.lora_int_id in llm.llm_engine.list_loras()
            else:
                assert not llm.llm_engine.list_loras()
            seen = saved_batches(OUT, code, len(rows)); done += len(seen)
            assert all(x['item_id']==rows[i]['item_id'] for i,x in seen.items())
            # Use the exact original prompt ordering and 48-request group boundaries.
            batches = [list(range(i,min(i+48,len(rows)))) for i in range(0,len(rows),48)]
            for group in batches:
                indices = [i for i in group if i not in seen]
                if not indices:
                    continue
                batch = []
                for i, completion in zip(indices, get(indices, req, params), strict=True):
                    if not completion.text.strip():
                        completion = get([i], req, params)[0]
                    assert completion.text.strip() and completion.finish_reason in {'stop','length'}
                    assert '<think>' not in completion.text and '</think>' not in completion.text
                    tokens = list(completion.token_ids)
                    assert 0 < len(tokens) <= CAP
                    prefix = (tokenizer.decode(tokens[:512], skip_special_tokens=True)
                              if len(tokens)>512 else completion.text)
                    batch.append(dict(index=i, item_id=rows[i]['item_id'], model_code=code,
                                      response=completion.text, input_tokens=len(ids[i]),
                                      output_tokens=len(tokens), finish_reason=completion.finish_reason,
                                      reached_cap=int(len(tokens)==CAP), prefix_512=prefix,
                                      output_token_ids=tokens, stop_reason=completion.stop_reason))
                dest = OUT/f'{code}-{indices[0]:04}.jsonl'; tmp = dest.with_suffix('.tmp')
                assert not dest.exists()
                tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in batch)); tmp.replace(dest)
                done += len(batch)
                save(OUT/'progress.json', dict(status='running', done=done, expected=2800,
                                             elapsed_seconds=time.monotonic()-start))
                output.commit()
                print(f'Saved {done}/2800 paired-cap responses.', flush=True)
        assert done==2800
        done_rows = [x for r in selected for x in saved_batches(OUT,r['model_code'],700).values()]
        final = dict(status='complete', done=done, expected=2800, failed=0,
                     elapsed_seconds=time.monotonic()-start,
                     finish_counts=dict(Counter(x['finish_reason'] for x in done_rows)))
        save(OUT/'progress.json', final); output.commit()
        return final
    except Exception as e:
        save(OUT/'progress.json', dict(status='failed', phase=state, done=done, expected=2800, error=repr(e)))
        output.commit()
        raise


@app.local_entrypoint()
def run():
    print(evaluate.remote())
