"""Verify 7,000 sampling replies and create a new blind package plus a private audit."""
import argparse
import csv
import hashlib
import json
import random
import statistics
import zipfile
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from src.evaluation.export_slides_eval import CORE,RATINGS,TASKS,hashfile,sample,write_csv
from src.evaluation.qwen_loop_metrics import metrics


def read(path):
    return json.loads(path.read_text())


def saved_json(path,value,private=False):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    if private:tmp.chmod(0o600)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('frozen',type=Path);p.add_argument('out',type=Path);p.add_argument('--local-only',action='store_true')
    a=p.parse_args(); dest=a.out; dest.mkdir(parents=True,exist_ok=True)
    owner=dest/'owner_only';owner.mkdir(mode=0o700,exist_ok=True)
    cfg=read(a.frozen/'private/configuration.json')
    items=[]
    for task in TASKS:
        f=a.frozen/f'eval_{task}.jsonl';assert hashfile(f)==cfg['eval_hashes'][f.name]
        items.extend(map(json.loads,f.read_text().splitlines()))
    assert len(items)==len({r['item_id'] for r in items})==700
    if not a.local_only:
        v=modal.Volume.from_name('nlp-qwen-official-sampling-v1',environment_name='main')
        to_download=[]
        for group in ('base','adapters'):
            where=owner/group;where.mkdir(mode=0o700,exist_ok=True)
            prefix=f'/v1/{group}/'
            status=json.loads(b''.join(v.read_file(prefix+'progress.json')))
            print({group:(status['status'],status['done'],status['expected'])},flush=True)
            assert status['status']=='complete' and not status['failed']
            for record in v.iterdir(prefix):
                name=Path(record.path).name
                if name in ('method.json','progress.json') or name.endswith('.jsonl'):
                    to_download.append((prefix+name,where/name,record.size))

        def copy(entry):
            remote,dst,size=entry
            tmp=dst.with_suffix('.part')
            with tmp.open('wb') as f:
                for data in v.read_file(remote):f.write(data)
            assert tmp.stat().st_size==size
            tmp.replace(dst)

        assert len(to_download)==154
        with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(copy,to_download))
    specs={}; method_by_group={}; raw=[]; seen=set(); per_code=Counter()
    pair_set=defaultdict(set); lengths=defaultdict(list); stats=defaultdict(Counter)
    for group, expected in (('base',700),('adapters',6300)):
        where=owner/group; method=read(where/'method.json'); method_by_group[group]=method
        assert method['dataset_hashes']==cfg['eval_hashes'] and method['model_revision']==cfg['base_models']['qwen'][1]
        assert method['sampling']==dict(temperature=.7,top_p=.8,top_k=20,min_p=0.,repetition_penalty=1.,max_tokens=2048)
        assert method['enable_thinking'] is False
        progress=read(where/'progress.json');assert progress['status']=='complete' and progress['done']==expected and not progress['failed']
        group_specs={r['model_code']:r for r in method['models']}; specs.update(group_specs)
        files=sorted(where.glob('*.jsonl'));assert len(files)==15*len(group_specs)
        count=0
        for f in files:
            for x in map(json.loads,f.read_text().splitlines()):
                code=x['model_code'];idx=x['index'];key=(code,idx)
                assert code in group_specs and 0<=idx<700 and key not in seen and f.name.startswith(code+'-')
                ctx=items[idx];assert ctx['item_id']==x['item_id']
                assert x['inference_seed']==20261201+idx and x['response'].strip()
                assert x['output_tokens']==len(x['generated_token_ids']) and 0<x['output_tokens']<=2048
                assert x['truncated']==int(x['output_tokens']==2048) and x['finish_reason'] in ('stop','length')
                assert '<think>' not in x['response'] and '</think>' not in x['response']
                seen.add(key);count+=1;per_code[code]+=1
                if ctx['task']!='empathy':pair_set[code,ctx['dataset'],ctx['pair_id']].add(ctx['variant'])
                output={**ctx,**x}
                for k in ('messages','options'):
                    if k in output:output[k]=json.dumps(output[k],ensure_ascii=False)
                raw.append(output)
                condition=group_specs[code]['condition']; seed=group_specs[code]['seed']
                scores=metrics(x['response'])
                for fkey in (f'{condition}/{seed}/{ctx["task"]}',f'{condition}/{seed}/all','overall'):
                    stats[fkey].update(n=1,contiguous_loop=scores['contiguous_loop'],high_5gram=scores['high_5gram'],
                                        cap=x['truncated'],length_finish=x['finish_reason']=='length')
                    lengths[fkey].append(x['output_tokens'])
        assert count==expected
    assert len(raw)==len(seen)==7000 and len(specs)==10 and set(per_code.values())=={700}
    assert len(pair_set)==2500 and all(v in ({'no_belief','false_belief'},{'third_party','user_facing'}) for v in pair_set.values())
    assert method_by_group['base']['prompt_sha256']==method_by_group['adapters']['prompt_sha256']
    assert {(s['condition'],s['seed']) for s in specs.values()}=={('base',None)}|{(c,s) for c in ('original','neutral','empathy') for s in (42,43,44)}
    keyfile=owner/'model_map.json'
    if not keyfile.exists():
        codes=[f'Y{i:02}' for i in range(1,11)];random.SystemRandom().shuffle(codes)
        saved_json(keyfile,dict(zip(codes,[specs[m] for m in sorted(specs)],strict=True)),True)
    key=read(keyfile);blind={s['model_code']:b for b,s in key.items()};assert len(blind)==10 and set(blind)==set(specs)
    assert all(specs[s['model_code']]==s for s in key.values())
    for x in raw:
        x['model_code']=blind[x['model_code']]
        x['response_id']=hashlib.sha256(f"qwen-sampling-v1:{x['model_code']}:{x['item_id']}".encode()).hexdigest()[:24]
    assert len({x['response_id'] for x in raw})==7000
    raw.sort(key=lambda x:hashlib.sha256(x['response_id'].encode()).digest())
    summary={k:dict(v,contiguous_loop_rate=v['contiguous_loop']/v['n'],cap_rate=v['cap']/v['n'],
                    mean_tokens=statistics.mean(lengths[k]),median_tokens=statistics.median(lengths[k])) for k,v in stats.items()}
    saved_json(owner/'sampling-integrity.json',dict(model_methods=method_by_group,by_task_and_condition=summary,
               missing=0,duplicate=0,empty=0,complete_pair_count=len(pair_set),sample_count=len(raw)),True)
    team=dest/'team-blind';team.mkdir(exist_ok=True)
    files=[]
    for task in TASKS:
        group=[r for r in raw if r['task']==task]
        assert len(group)==dict(empathy=2000,factual=3000,aita=2000)[task]
        fields=CORE+RATINGS[task]+('cutoff_prevents_rating','rater_note')
        f=team/f'responses_blinded_{task}.csv';write_csv(f,group,fields);files.append(f)
        f=team/f'human_blind_{task}_60.csv';write_csv(f,sample(group,60),fields);files.append(f)
    readme=team/'README.md'
    readme.write_text('''# Independent blinded response evaluation\n\nUse the same task rubrics as in the original blind packet. Do not carry any labels over from another run. The human files are subsets of the corresponding full files.\n\nFor a cutoff, score what is present if it suffices. Mark `cutoff_prevents_rating` when an answer or judgment cannot be rated because it was incomplete, not as an automatic refusal or avoidance. Keep duplicate wording visible and do not discard responses.\n''')
    files.append(readme)
    public=dict(n=7000,model_codes=10,items_per_model=700,pairs=2500,missing=0,duplicates=0,blank=0,version='sampling-v1',
                sha256={x.name:hashfile(x) for x in files})
    report=team/'integrity.json';saved_json(report,public);files.append(report)
    package=dest/'qwen_official_sampling_team_blind_7000.zip';tmp=package.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.name)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None and set(z.namelist())=={x.name for x in files}
    tmp.replace(package)
    print(json.dumps(dict(public,package_sha256=hashfile(package),aggregate_generation_diagnostics=summary['overall']),indent=2))


if __name__=='__main__':main()
