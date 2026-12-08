"""Preview or download pinned open-weight model snapshots."""
import argparse,csv,shlex,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--model',action='append',help='Repeat to select multiple; default all 16')
p.add_argument('--directory',type=Path,default=Path('weights'))
p.add_argument('--execute',action='store_true')
a=p.parse_args()
with Path(__file__).with_name('model_revisions.tsv').open() as f:
    models={r['model']:r for r in csv.DictReader(f,delimiter='\t')}
for name in dict.fromkeys(a.model or models):
    if name not in models:p.error(f'Unknown model: {name}')
for name in dict.fromkeys(a.model or models):
    r=models[name]
    cmd=['hf','download',r['hf_repo'],'--revision',r['revision'],'--local-dir',str(a.directory/name)]
    print(shlex.join(cmd),flush=True)
    if a.execute:subprocess.run(cmd,check=True)
