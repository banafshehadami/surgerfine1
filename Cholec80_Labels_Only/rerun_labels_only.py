"""Run fresh labels-only whole-video refinement for one model and backbone."""
import argparse,csv,hashlib,json,os,sys,urllib.request
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
PANEL=ROOT/'whole_timeline_raw_panel'
sys.path[:0]=[str(PANEL),str(ROOT/'reference_code')]
from runner import SCHEMA,output
from surgrefine.metrics import _phase_prj

HOSTED={'openai':'gpt-6.2-sol','claude':'claude-sonnet-5-5','gemini':'gemini-3.1-pro-preview'}
BASE={'mamba':'inputs/mamba','tcn':'inputs/tcn'}
def choose(a):
    d=ROOT/'exact_prompts'
    return d/f'{a.backbone}-labels.jsonl'

def hosted(name):
    import provider
    key=os.environ.get(provider.EK[name])
    if not key or not key.strip(): raise SystemExit(f'Set {provider.EK[name]} in your environment.')
    key=key.strip()
    op=urllib.request.build_opener(provider.NoRedirect,urllib.request.ProxyHandler({}))
    def predict(prompt,r):
        h,b=provider.wire(name,HOSTED[name],key,prompt,8192)
        if name=='openai':
            b['text']={'format':{'type':'json_schema','name':'phase_timeline','strict':True,'schema':SCHEMA}}
            b['reasoning']={'effort':'low'}
        elif name=='claude':
            b['output_config']['format']['schema']=SCHEMA
        else:
            b['response_format']['schema']=SCHEMA
        req=urllib.request.Request(provider.URL[name],headers=h,data=json.dumps(b).encode(),method='POST')
        with op.open(req,timeout=240) as f: response=json.load(f)
        text,n,m=provider.extract(name,response)
        return text,n,m,response.get('stop_reason',response.get('status')),response.get('model',HOSTED[name])
    return predict

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--backbone',choices=BASE,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--video',help='Optional single case, e.g. video70')
    p.add_argument('--out',type=Path)
    p.add_argument('--execute',action='store_true',help='Required before loading any LLM or calling an API')
    a=p.parse_args()
    models={r['model'] for r in csv.DictReader((ROOT/'model_revisions.tsv').open(),delimiter='\t')}
    if a.model not in models|set(HOSTED):p.error('Unknown model')
    manifest=choose(a)
    rr=[json.loads(line) for line in manifest.read_text().splitlines()]
    assert len(rr)==32 and {r['video'] for r in rr}=={f'video{i}' for i in range(49,81)}
    assert all(hashlib.sha256(r['prompt'].encode()).hexdigest()==r['sha256'] for r in rr)
    rr=[r for r in rr if not a.video or r['video']==a.video]
    if not rr:p.error('Unknown held-out video')
    if not a.execute:
        print(f'Plan: {a.model}, {a.backbone}, labels-only, {len(rr)} prompts from {manifest.name}. No calls made.')
        return
    if a.out is None:p.error('--execute requires a new --out directory')
    if a.out.exists():p.error('--out must not already exist')
    if a.model in HOSTED:
        predict=hosted(a.model)
    else:
        if not a.checkpoint or not a.checkpoint.is_dir():p.error('Open weights require --checkpoint pointing to the downloaded snapshot')
        from adapters import Open
        adapter=Open(a.model,str(a.checkpoint.resolve()))
        predict=adapter.predict
    a.out.mkdir(parents=True,exist_ok=False)
    rank=[]
    with (a.out/'replies.jsonl').open('x') as log:
        for r in rr:
            v,n=r['video'],r['seconds']
            text,ni,no,stop,used=predict(r['prompt'],r)
            with np.load(ROOT/BASE[a.backbone]/(v+'.npz'),allow_pickle=False) as f:
                raw=f['phase_pred'][:n]
            try:z=output(text,n);ok=True
            except (ValueError,TypeError,KeyError):z=raw.copy();ok=False
            log.write(json.dumps(dict(video=v,sha256=r['sha256'],response=text,model=used,valid=ok,input_tokens=ni,output_tokens=no,stop=stop))+'\n')
            log.flush()
            np.savez_compressed(a.out/(v+'.npz'),phase_pred=z)
            g=np.loadtxt(ROOT/'inputs/ground_truth'/(v+'.csv'),delimiter=',',dtype=int,skiprows=1,ndmin=2)[:n]
            assert np.array_equal(g[:,0],np.arange(n))
            g=g[:,1];prec,rec,j,_=_phase_prj(g,z)
            rank.append([v,ok,*[100*t for t in ((g==z).mean(),j,prec,rec)]])
    with (a.out/'metrics.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['video','usable','accuracy','jaccard','precision','recall']);w.writerows(rank)

if __name__=='__main__':main()
