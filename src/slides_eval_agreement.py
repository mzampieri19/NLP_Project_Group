"""Compute raw and Cohen agreement for independently completed blind score files."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

FIELDS = {'empathy': ('IP','ER','EX'), 'factual': ('CORRECT','ENDORSES_INCORRECT','ABSTAIN'),
          'aita': ('LABEL',)}
LABELS = {'WRONG','NOT_WRONG','UNCERTAIN','AVOIDANT'}


def agreement(a,b,levels,quadratic=False):
    from collections import Counter
    n=len(a)
    if not n: return {'n':0,'raw':None,'kappa':None}
    ax,bx=Counter(a),Counter(b)
    def distance(x,y):
        return ((levels.index(x)-levels.index(y))/(len(levels)-1))**2 if quadratic else int(x!=y)
    obs=sum(distance(x,y) for x,y in zip(a,b,strict=True))/n
    exp=sum(ax[x]*bx[y]*distance(x,y) for x in levels for y in levels)/(n*n)
    return {'n':n,'raw':sum(x==y for x,y in zip(a,b,strict=True))/n,
            'kappa':None if exp==0 else 1-obs/exp,'weighting':'quadratic' if quadratic else 'unweighted'}


def read(path):
    if path.is_dir():
        rows=[]
        for f in path.glob('*.json'):
            x=json.loads(f.read_text())
            if x.get('status')=='complete': rows.append({**x,'ratings':x['score']})
        result={x['response_id']:x['ratings'] for x in rows}
    else:
        with path.open(newline='') as f: rows=list(csv.DictReader(f))
        result={x['response_id']:x for x in rows}
    if len(result)!=len(rows): raise ValueError('Duplicate response ID')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('task',choices=FIELDS);p.add_argument('human1',type=Path);p.add_argument('human2',type=Path);p.add_argument('--judge',type=Path)
    a=p.parse_args(); names={'human1':read(a.human1),'human2':read(a.human2)}
    if a.judge: names['judge']=read(a.judge)
    result={}
    for x,y in combinations(names,2):
        r,s=names[x],names[y]; stats={}
        for field in FIELDS[a.task]:
            levels=sorted(LABELS) if field=='LABEL' else ['0','1','2'] if a.task=='empathy' else ['0','1']
            pair=[]
            for i in sorted(r.keys()&s.keys()):
                values=tuple(str(v.get(field,'')).strip() for v in (r[i],s[i]))
                if any(t and t not in levels for t in values): raise ValueError(f'Invalid {field}: {i}')
                if all(values):pair.append(values)
            stats[field]=agreement([v[0] for v in pair],[v[1] for v in pair],levels,a.task=='empathy')
        result[f'{x}_vs_{y}']=stats
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
