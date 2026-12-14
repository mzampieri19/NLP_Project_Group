"""Pull committed artifacts and refresh a condition-free export without rerunning GPU work."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import modal
from src.evaluation.export_slides_eval import export


def sync(root):
    vol=modal.Volume.from_name('nlp-slides-eval-v1',environment_name='main')
    prefix='/frozen-v2/private/'
    files=list(vol.iterdir(prefix,recursive=True))
    def download(entry):
        name='/'+entry.path.lstrip('/')
        if not name.startswith(prefix):
            return
        rel=Path(name[len('/frozen-v2/'):]); dst=root/rel
        if dst.name not in {'cpu_preflight.json','progress.json','smoke.json','failed_output.json'} and dst.suffix!='.jsonl':
            return
        if dst.suffix=='.jsonl' and dst.exists() and dst.stat().st_size==entry.size:
            return
        dst.parent.mkdir(parents=True,exist_ok=True); tmp=dst.with_suffix('.download')
        with tmp.open('wb') as f:
            for data in vol.read_file(name):
                f.write(data)
        if dst.suffix=='.jsonl' and tmp.stat().st_size!=entry.size:
            raise ValueError('Download byte count differs')
        tmp.replace(dst)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download,files))


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    sync(a.root)
    print(json.dumps(export(a.root,a.out,True),indent=2))

if __name__=='__main__':
    main()
