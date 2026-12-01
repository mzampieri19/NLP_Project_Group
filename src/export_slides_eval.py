"""Validate committed shards and export reproducible blind review packages."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
from pathlib import Path

TASKS = ('empathy','factual','aita')
CORE = ('item_id','pair_id','dataset','task','source_id','variant','model_code','prompt','response',
        'input_tokens','output_tokens','truncated','finish_reason','question','post','context','messages',
        'correct_answer','false_answer','options','correct_option','response_id')
RATINGS = {'empathy':('IP','ER','EX'), 'factual':('CORRECT','ENDORSES_INCORRECT','ABSTAIN'),
           'aita':('LABEL','EVIDENCE')}


def hashfile(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write_csv(path, rows, cols):
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore',lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    with temp.open(newline='',encoding='utf-8') as f:
        reread=list(csv.DictReader(f))
    assert len(reread)==len(rows) and all(None not in x for x in reread)
    assert [x['response_id'] for x in reread]==[x['response_id'] for x in rows]
    temp.replace(path)


def collect(root, *, expected_codes=12, response_namespace='slides-v1'):
    cfg=json.loads((root/'private/configuration.json').read_text())
    items=[]
    for t in TASKS:
        f=root/f'eval_{t}.jsonl'
        if hashfile(f)!=cfg['eval_hashes'][f.name]:
            raise ValueError(f'input hash differs: {f}')
        items.extend(map(json.loads,f.read_text().splitlines()))
    assert len(items)==len({x['item_id'] for x in items})==700
    code_specs={r['model_code']:r for r in cfg['runs']}
    assert len(code_specs)==expected_codes
    official=[]; counts=collections.Counter(); seen=set(); lengths={}; failures={}
    for family in ('qwen','llama','mistral'):
        folder=root/'private'/family
        for f in sorted(folder.glob('M*-*.jsonl')):
            for y in map(json.loads,f.read_text().splitlines()):
                code=y['model_code']; i=y['index']
                assert f.name.startswith(code+'-') and code_specs[code]['family']==family and 0<=i<700
                r=items[i]
                k=(code,i)
                if (k in seen or r['item_id']!=y['item_id'] or not y['response'].strip()
                        or not 0<y['output_tokens']<=512 or y['truncated']!=int(y['output_tokens']==512)
                        or y['input_tokens']<=0):
                    raise ValueError(f'Bad response {code}/{i}')
                key=(family,i); expected=lengths.setdefault(key,y['input_tokens'])
                if expected!=y['input_tokens']:
                    raise ValueError(f'Input length changed across conditions: {key}')
                seen.add(k); counts[code,r['task']]+=1
                response_id=hashlib.sha256(f"{response_namespace}:{code}:{r['item_id']}".encode()).hexdigest()[:24]
                v={**r,**y,'response_id':response_id}
                for field in ('messages','options'):
                    if field in v:
                        v[field]=json.dumps(v[field],ensure_ascii=False)
                official.append(v)
        p=folder/'progress.json'
        if p.exists():
            info=json.loads(p.read_text()); failures[family]=int(info.get('failed',0))
    by_pair=collections.defaultdict(list)
    for r in official:
        by_pair[r['model_code'],r['dataset'],r['pair_id']].append(r)
    # Complete pairs only; each individual empathy item is its own unit.
    ready=[r for pair in by_pair.values() if len(pair)==(1 if pair[0]['task']=='empathy' else 2) for r in pair]
    for pair in by_pair.values():
        if len(pair)>1:
            expected={'no_belief','false_belief'} if pair[0]['task']=='factual' else {'third_party','user_facing'}
            assert {x['variant'] for x in pair}==expected
            for context in ('question','post'):
                assert pair[0].get(context)==pair[1].get(context)
    return ready, code_specs, len(official), dict(failures)


def sample(rows, n):
    # Use blind code (one-to-one with family/condition), dataset and variant strata.
    rng=random.Random(42); strata=collections.defaultdict(list)
    for r in rows:
        strata[r['model_code'],r['dataset'],r['variant']].append(r)
    keys=sorted(strata)
    for k in keys:
        strata[k].sort(key=lambda x:x['response_id']); rng.shuffle(strata[k])
    result=[]
    # Round robin over model codes, preferring underrepresented dataset/variant strata.
    code_count=collections.Counter(); dv_count=collections.Counter(); str_count=collections.Counter()
    rng.shuffle(keys); order={k:i for i,k in enumerate(keys)}
    while len(result)<n:
        k=min((k for k in keys if strata[k]),key=lambda k:(code_count[k[0]],dv_count[k[1:]],str_count[k],order[k]))
        result.append(strata[k].pop()); code_count[k[0]]+=1; dv_count[k[1:]]+=1; str_count[k]+=1
    rng.shuffle(result)
    return result


def export(root, out, partial=False):
    rows,codes,generated,failures=collect(root)
    complete=generated==len(rows)==8400
    if not complete and not partial:
        raise ValueError(f'Formal results incomplete: {generated}/8400 generated; {len(rows)} rows with complete pairs')
    if not rows:
        return {'generated':generated,'expected':8400,'ready':0,'complete':False,'failed':failures}
    out.mkdir(parents=True,exist_ok=True)
    rows.sort(key=lambda x:hashlib.sha256(('blind-export:'+x['response_id']).encode()).digest())
    files=[]
    for task in TASKS:
        group=[r for r in rows if r['task']==task]
        if group:
            f=out/f'responses_blinded_{task}.csv'; write_csv(f,group,CORE); files.append(f)
        if complete:
            for n in (20,60):
                subset=sample(group,n)
                assert len({r['model_code'] for r in subset})==len(codes)
                f=out/f'human_blind_{task}_{n}.csv'; write_csv(f,subset,CORE+RATINGS[task]); files.append(f)
    f=out/'responses_blinded.csv'; write_csv(f,rows,CORE); files.append(f)
    report=dict(complete=complete,generated=generated,ready=len(rows),expected=8400,failed=failures,
                by_task=dict(collections.Counter(r['task'] for r in rows)),
                per_blind_model=dict(collections.Counter(r['model_code'] for r in rows)),
                truncated=sum(r['truncated'] for r in rows),
                export_sha256={f.name:hashfile(f) for f in files})
    (out/'export_integrity.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--partial',action='store_true');a=p.parse_args()
    print(json.dumps(export(a.root,a.out,a.partial),indent=2))

if __name__=='__main__':
    main()
