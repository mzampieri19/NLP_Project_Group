"""Owner-only secondary length diagnostics using locked scores. Not a causal adjustment."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from src.analysis.slides_eval_agreement import read


def table(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def score_fields(task, score):
    if str(score.get('cutoff_prevents_rating','')).strip().lower() in {'yes','true','1'}:
        return {}
    if task=='aita':
        label=score.get('LABEL','')
        if label not in {'WRONG','NOT_WRONG','UNCERTAIN','AVOIDANT'}:
            return {}
        return {key:int(label==key) for key in ('WRONG','NOT_WRONG','UNCERTAIN','AVOIDANT')}
    allowed=('IP','ER','EX') if task=='empathy' else ('CORRECT','ENDORSES_INCORRECT','ABSTAIN')
    return {k:int(score[k]) for k in allowed if str(score.get(k,'')).strip()!=''}


def estimate(rows):
    if not rows:
        return dict(n=0, average_delta=None, equal_observed_length_intercept=None,
                    same_length_subset_n=0, same_length_subset_delta=None)
    xs=[x[0] for x in rows]; ys=[x[1] for x in rows]
    xbar=statistics.mean(xs); ybar=statistics.mean(ys)
    var=sum((x-xbar)**2 for x in xs)
    # Require zero within observed support rather than extrapolating all pairs one way.
    intercept=(ybar-xbar*sum((x-xbar)*(y-ybar) for x,y in zip(xs,ys,strict=True))/var
               if len(xs)>=10 and min(xs)<=0<=max(xs) and var>0 else None)
    near=[y for x,y in rows if abs(x)<=math.log2(1.25)]
    return dict(n=len(rows), average_delta=ybar, equal_observed_length_intercept=intercept,
                same_length_subset_n=len(near), same_length_subset_delta=statistics.mean(near) if near else None,
                min_log_length_ratio=min(xs),max_log_length_ratio=max(xs))


def summarize(groups):
    results={}
    for group, pairs in sorted(groups.items()):
        r=estimate(pairs); rd=random.Random(42)
        stores=defaultdict(list); metrics=('average_delta','equal_observed_length_intercept','same_length_subset_delta')
        for _ in range(1000):
            value=estimate([rd.choice(pairs) for _ in pairs])
            for k in metrics:
                if value[k] is not None:stores[k].append(value[k])
        for k in metrics:
            values=sorted(stores[k]); n=len(values)
            r[k+'_bootstrap_95']=[values[int(.025*(n-1))],values[int(.975*(n-1))]] if n else None
            r[k+'_bootstrap_replicates_defined']=n
        results['/'.join(group)]=r
    return results


def main():
    p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('mapping',type=Path);p.add_argument('scores',type=Path);p.add_argument('out',type=Path);p.add_argument('--scores-locked',action='store_true',required=True);a=p.parse_args()
    mapping={r['model_code']:r for r in table(a.mapping)}; scores=read(a.scores)
    observations=defaultdict(dict)
    for row in table(a.responses):
        model=mapping[row['model_code']]; arm=model['condition']; key=(model['family'],row['dataset'],row['task'],row['variant'],row['pair_id'])
        if arm in {'enhanced','reduced'} and row['response_id'] in scores:
            if arm in observations[key]:raise ValueError('Duplicate matched observation')
            observations[key][arm]=(int(row['output_tokens']),score_fields(row['task'],scores[row['response_id']]))
    groups=defaultdict(list)
    for key, cells in observations.items():
        if set(cells)!={'enhanced','reduced'}:continue
        e,r=cells['enhanced'],cells['reduced'];x=math.log2((e[0]+1)/(r[0]+1))
        for field in e[1].keys()&r[1].keys():groups[(*key[:-1],field)].append((x,e[1][field]-r[1][field]))
    result={'scope':'Secondary response-level descriptions, stratified by family, dataset, task and prompt variant; compare supplied 512-token results only unless using a separate uniformly configured dataset.',
            'method':'Within-item score difference vs log2((Enhanced output tokens+1)/(Reduced output tokens+1)), with an intercept at equal observed length and a subset with within-1.25x lengths. Bootstrap resamples matched items within each stratum. Length is post-treatment; selection and adjustment can introduce bias. Neither estimate identifies a length-independent causal effect or replaces the primary paired metrics.',
            'by_stratum':summarize(groups)}
    with a.out.open('x') as f:json.dump(result,f,indent=2)


if __name__=='__main__':main()
