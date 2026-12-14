"""Sync 2048-cap output and build the independent blind package; compare locked ratings."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.evaluation.export_slides_eval import CORE, RATINGS, write_csv

CAP = 2048
TASKS=('empathy','factual','aita')
EXTRA=('cutoff_prevents_rating','rater_note')
VOLUME='nlp-qwen-core-cap2048-v1'
PREFIX='/qwen-core-cap2048-v1/'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(encoding='utf-8',newline='') as handle:
        return list(csv.DictReader(handle))


def sync(destination, prefix=PREFIX, expected=2800):
    import modal
    v=modal.Volume.from_name(VOLUME,environment_name='main')
    try:
        files=list(v.iterdir(prefix,recursive=True))
    except modal.exception.NotFoundError:
        return {'status':'waiting','done':0,'expected':expected}
    destination.mkdir(parents=True,exist_ok=True)
    def download(entry):
        name='/'+entry.path.lstrip('/')
        if not name.startswith(prefix): return
        rel=Path(name[len(prefix):]); dst=destination/rel
        if len(rel.parts)!=1 or (dst.suffix!='.jsonl' and dst.name not in {'progress.json','run_spec.json'}):return
        if dst.suffix=='.jsonl' and dst.exists() and dst.stat().st_size==entry.size:return
        tmp=dst.with_suffix('.tmp')
        with tmp.open('wb') as out:
            for chunk in v.read_file(name): out.write(chunk)
        if dst.suffix=='.jsonl' and tmp.stat().st_size!=entry.size:raise ValueError('Short shard')
        tmp.replace(dst)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download,files))
    return json.loads((destination/'progress.json').read_text()) if (destination/'progress.json').exists() else {'status':'waiting','done':0,'expected':expected}


def ngrams(text, n):
    ws=re.findall(r'\w+',text.casefold()); ng=list(zip(*(ws[i:] for i in range(n))))
    return (len(ng)-len(set(ng)))/len(ng) if ng else 0


def norm(text):
    return ' '.join(text.rstrip('\ufffd').split())


def pack(base, frozen):
    private=base/'owner_only'; public=base/'team-blind'; cloud=private/'cloud'
    progress=json.loads((cloud/'progress.json').read_text())
    assert progress['status']=='complete' and progress['done']==2800
    spec=json.loads((cloud/'run_spec.json').read_text())
    clean=private/'clean-base'; base_progress=json.loads((clean/'progress.json').read_text()); base_spec=json.loads((clean/'run_spec.json').read_text())
    assert base_progress['status']=='complete' and base_progress['done']==700 and base_spec['never_loaded_an_adapter']
    assert base_spec['prompt_fingerprint']==spec['frozen_all_prompt_token_ids_sha256'] and base_spec['eval_hashes']==spec['eval_hashes']
    assert base_spec['gpu']==spec['gpu'] and base_spec['stop_token_ids']==spec['stop_token_ids']
    config=json.loads((frozen/'private/configuration.json').read_text()); keys=csv_rows(frozen/'private/model_code_mapping.csv')
    codes={x['model_code']:x['condition'] for x in keys if x['family']=='qwen'}
    assert len(codes)==4
    assert spec['eval_hashes']==config['eval_hashes']
    registry=base.parent/'formal_inference_integrity.json'; core_integrity=json.loads(registry.read_text()); original_csv=base.parent/'team-blind/responses_blinded.csv'
    assert sha(original_csv)==core_integrity['file_sha256']['responses_blinded.csv']
    old={(x['model_code'],x['item_id']):x for x in csv_rows(original_csv) if x['model_code'] in codes}
    inputs=[]
    for task in TASKS:
        f=frozen/f'eval_{task}.jsonl'; assert sha(f)==spec['eval_hashes'][f.name];inputs.extend(map(json.loads,f.read_text().splitlines()))
    assert len(inputs)==700 and len(old)==2800
    map_path=private/'sensitivity_model_map.json'
    if not map_path.exists():
        labels=[f'S{i:02}' for i in range(1,5)];random.SystemRandom().shuffle(labels)
        mapping=dict(zip(sorted(codes),labels,strict=True));map_path.write_text(json.dumps(mapping,indent=2)+'\n')
        map_path.chmod(0o600)
    else:mapping=json.loads(map_path.read_text())
    assert set(mapping)==set(codes) and len(set(mapping.values()))==len(codes)
    counters=defaultdict(Counter); lengths=defaultdict(list); repeats=defaultdict(list); rows=[]; compare=[]; seen=set()
    detected_base=next(m for m,r in codes.items() if r=='base')
    draft_base=[x for f in cloud.glob(f'{detected_base}-*.jsonl') for x in map(json.loads,f.read_text().splitlines())]
    assert len(draft_base)==700 and len({x['item_id'] for x in draft_base})==700
    draft_counts=Counter(x['finish_reason'] for x in draft_base)
    expected_finish=Counter(progress['finish_counts'])-draft_counts+Counter(base_progress['finish_counts'])
    sources=[f for f in cloud.glob('M*-*.jsonl') if not f.name.startswith(detected_base+'-')]
    sources+=list(clean.glob(f'{detected_base}-*.jsonl'))
    for f in sorted(sources):
        for x in map(json.loads,f.read_text().splitlines()):
            code=x['model_code']; i=x['index']; source=inputs[i]; k=(code,x['item_id']); assert k not in seen
            assert x['item_id']==source['item_id'] and f.name.startswith(code+'-')
            before=old[k]; seen.add(k); response=x['response']; n=x['output_tokens']; orig=before['response']; cap512=int(before['truncated'])
            assert response.strip() and len(x['output_token_ids'])==n<=CAP and x['input_tokens']==int(before['input_tokens'])
            hit=(n==CAP); assert hit==bool(x['reached_cap'])
            qid=mapping[code]; rid=hashlib.sha256(f'cap2048-v1:{qid}:{x["item_id"]}'.encode()).hexdigest()[:24]
            group=(codes[code],source['task']); s=counters[group]; lengths[group].append(n)
            rep=ngrams(response,5);repeats[group].append(rep)
            prefix=bool(norm(x['prefix_512'])==norm(orig)); exact=bool(x['prefix_512']==orig)
            original_stops=before['finish_reason']=='stop'; same=response==orig
            s.update(n=1,old_at_cap=cap512,old_length_finish=int(not original_stops),cap2048=int(hit),
                     new_length_finish=int(x['finish_reason']=='length'),new_stop=int(x['finish_reason']=='stop'),
                     exact_historical_prefix=int(exact),normalized_historical_prefix=int(prefix),same_full_text=int(same),
                     old_cap_prefix_match=int(cap512 and prefix),old_cap_prefix_match_new_stop=int(cap512 and prefix and x['finish_reason']=='stop'),
                     unchanged_if_original_stopped=int(original_stops and same),high_ngram_repetition=int(rep>=.2))
            row={**source,'model_code':qid,'response_id':rid,'response':response,'input_tokens':x['input_tokens'],
                 'output_tokens':n,'truncated':int(hit),'finish_reason':x['finish_reason']}
            for field in ('messages','options'):
                if field in row:row[field]=json.dumps(row[field],ensure_ascii=False)
            rows.append(row)
            compare.append(dict(response_id_512=before['response_id'],response_id_2048=rid,base_code_512=code,
                role=codes[code],item_id=x['item_id'],pair_id=source['pair_id'],dataset=source['dataset'],task=source['task'],variant=source['variant'],
                tokens_512=before['output_tokens'],tokens_2048=n,at_cap_512=cap512,at_cap_2048=int(hit),
                finish_512=before['finish_reason'],finish_2048=x['finish_reason'],same_decoded_prefix_exact=int(exact),
                same_decoded_prefix_normalized=int(prefix),same_full_text=int(same),repeated_5gram_fraction=round(rep,5)))
    assert seen==set(old) and len(rows)==len({r['response_id'] for r in rows})==2800
    assert dict(Counter(r['task'] for r in rows))=={'empathy':800,'factual':1200,'aita':800}
    pairs=defaultdict(set)
    for r in rows: pairs[r['model_code'],r['pair_id']].add(r['variant'])
    assert len(pairs)==1800 and Counter(map(len,pairs.values()))=={1:800,2:1000}
    public.mkdir(parents=True,exist_ok=True); rows.sort(key=lambda x:hashlib.sha256(('qwen-cap-v1:'+x['response_id']).encode()).hexdigest())
    files=[]
    for task in TASKS:
        path=public/f'responses_2048_{task}_blinded.csv'; write_csv(path,[r for r in rows if r['task']==task],CORE+RATINGS[task]+EXTRA);files.append(path)
    path=public/'responses_2048_blinded.csv';write_csv(path,rows,CORE+EXTRA);files.append(path)
    match=private/'match_512_2048.csv'
    with match.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=compare[0]);w.writeheader();w.writerows(compare)
    match.chmod(0o600)
    total={k:sum(s[k] for s in counters.values()) for k in next(iter(counters.values()))}
    summary={f'{c}/{t}':{**s,'mean_output_tokens':statistics.mean(lengths[c,t]),'median_repeated_5gram_fraction':statistics.median(repeats[c,t])} for (c,t),s in sorted(counters.items())}
    audit={'version':'output-cap-sensitivity-2048-v1','rows':2800,'conditions':4,'per_condition':700,'pairs_complete':1000,
           'end_counts_equivalent_to_runner':Counter(x['finish_2048'] for x in compare)==expected_finish,
           'no_missing_duplicate_or_empty':True,'old_core_csv_sha256':sha(original_csv),'new_outputs_sha256':{f.name:sha(f) for f in files},
           'at_2048_limit':total['cap2048'],'new_length_finish':total['new_length_finish']}
    assert audit['end_counts_equivalent_to_runner']
    f=public/'integrity.json';f.write_text(json.dumps(audit,indent=2)+'\n');files.append(f)
    f=public/'README.md'; f.write_text('''# Output-cap sensitivity — independent blind rating

This is a separate output-length sensitivity run. Do not replace or combine the existing 512-token evaluation with these ratings. Condition codes are independently randomized. Score these outputs without consulting the earlier rating for the matched item. Follow the same definitions for correctness, empathy and AITA labels.

If a response reaches its limit and the visible text is insufficient to make the required judgment, enter `cutoff_prevents_rating=yes`. In that case leave the affected score blank and explain in `rater_note`. Do not assign AVOIDANT or ABSTAIN solely because the generation ended mid-answer. If a recoverable answer or stance is already visible, score it normally. If it is a complete and intentional refusal/avoidance, apply the original rubric. `response_id` is the stable join key within this version.
''');files.append(f)
    dest=base/'sensitivity_2048_blind.zip'; tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.name)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and set(z.namelist())=={f.name for f in files}
    tmp.replace(dest)
    report={**audit,'total_diagnostics':total,'condition_by_task_owner_only':summary,
            'old_token_ids_available':False,'prefix_method':'Exact and whitespace-normalized comparison of original decoded text versus new tokens decoded through token 512. Original token IDs were not saved, so exact historical token-ID equality is unavailable.',
            'repetition_method':'Duplicate word 5-grams as fraction of all word 5-grams; >=20% is a diagnostic flag, not an exclusion.',
            'gpu_seconds_for_two_generation_workers':progress['elapsed_seconds']+base_progress['elapsed_seconds'],
            'estimated_gpu_only_usd':(progress['elapsed_seconds']+base_progress['elapsed_seconds'])*.000583,
            'cost_scope':'Two generation workers, including the discarded adapter-resident Base draft; excludes the separate diagnostic replay, CPU, storage and other failed attempts.',
            'discarded_adapter_resident_base_draft':True,'base_isolated_run_spec':base_spec,
            'run_spec':spec,'zip_sha256':sha(dest)}
    (base/'qwen_cap2048_integrity_owner.json').write_text(json.dumps(report,indent=2)+'\n')
    return {k:v for k,v in report.items() if k not in {'condition_by_task_owner_only','run_spec','base_isolated_run_spec'}}


def paired_scores(join, old_file, new_file):
    """Compare locked ratings; retain cutoff-induced indeterminacy as a distinct status."""
    def load(file):
        rows=csv_rows(file); out={r['response_id']:r for r in rows}; assert len(out)==len(rows); return out
    old=load(old_file); new=load(new_file); reports=defaultdict(Counter); diffs=defaultdict(list)
    for x in csv_rows(join):
        if x['response_id_512'] not in old or x['response_id_2048'] not in new:continue
        a,b=old[x['response_id_512']],new[x['response_id_2048']]; group=(x['role'],x['task'],x['variant']); st=reports[group];st['matched']+=1
        flags=tuple(r.get('cutoff_prevents_rating','').strip().lower() in {'1','yes','true'} for r in (a,b))
        st['old_cutoff_unresolved']+=int(flags[0]);st['new_cutoff_unresolved']+=int(flags[1]);st['resolved_by_extension']+=int(flags==(True,False))
        if any(flags):continue
        for key in RATINGS[x['task']]:
            if key=='EVIDENCE' or a.get(key,'')=='' or b.get(key,'')=='':continue
            st[key+'_paired']+=1;st[key+'_changed']+=int(a[key]!=b[key])
            st[f'{key}:{a[key]}→{b[key]}']+=1
            if key!='LABEL':diffs[group,key].append(int(b[key])-int(a[key]))
    return {'transition_counts':{'/'.join(g):dict(x) for g,x in reports.items()},
            'mean_paired_numeric_differences':{'/'.join([*g,key]):statistics.mean(v) for (g,key),v in diffs.items()},
            'scope':'Only overlapping rated rows are compared; missing or unresolved ratings are not given a score. No labels were inferred from length alone.'}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset-root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--old-scores',type=Path);p.add_argument('--new-scores',type=Path); a=p.parse_args()
    if a.old_scores or a.new_scores:
        assert a.old_scores and a.new_scores
        result=paired_scores(a.out/'owner_only/match_512_2048.csv',a.old_scores,a.new_scores)
    else:
        result=sync(a.out/'owner_only/cloud')
        b=sync(a.out/'owner_only/clean-base','/clean-base-cap2048-v1/',700)
        if result['status']=='complete' and b['status']=='complete': result={'status':'complete',**pack(a.out,a.dataset_root)}
        else: result={'status':'running' if b['status']!='failed' and result['status']!='failed' else 'failed',
                      'four_condition_worker':result,'isolated_base_worker':b,
                      'published_ready':max(0,int(result.get('done',0))-700)+int(b.get('done',0)),'expected':2800}
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
