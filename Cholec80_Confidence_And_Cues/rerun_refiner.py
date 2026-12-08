"""Run one archived whole-video inference condition with fresh model replies."""
import argparse,csv,hashlib,json,math,os,sys,urllib.request
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
PANEL=ROOT/'whole_timeline_raw_panel'
sys.path[:0]=[str(PANEL),str(ROOT/'reference_code')]
from runner import SCHEMA,output
from surgrefine.metrics import _phase_prj

HOSTED={'openai':'gpt-6.2-sol','claude':'claude-sonnet-5-5','gemini':'gemini-3.1-pro-preview'}
BASE={'mamba':'results-414951','tcn':'tcn_gpt/tcn-input'}
VITERBI={'mamba':'mamba_viterbi/viterbi-input','tcn':'tcn_gpt/viterbi_then_gpt/viterbi-input'}
def choose(a):
    d=ROOT/'exact_prompts'
    return d/f'{a.backbone}-{a.method}.jsonl'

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

def restore_decoder():
    import ast
    p=ROOT/'tcn_gpt/viterbi/eval_viterbi.py'
    fn=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='decode')
    ns={'np':np}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),ns)
    c=json.loads((p.parent/'result/metrics.json').read_text())
    assert c['chosen_weight']==4
    return lambda x:ns['decode'](x,np.array(c['start_prior']),np.array(c['transitions']),4)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--backbone',choices=BASE,required=True)
    p.add_argument('--method',choices=('scores','objects'),required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--video',help='Optional single case, e.g. video70')
    p.add_argument('--out',type=Path)
    p.add_argument('--execute',action='store_true',help='Required before loading any LLM or calling an API')
    a=p.parse_args()
    models={r['model'] for r in csv.DictReader((ROOT/'model_revisions.tsv').open(),delimiter='\t')}
    if a.model not in models|set(HOSTED):p.error('Unknown model')
    if a.method.startswith('viterbi_then') and a.model!='claude':p.error('The archived Viterbi-first experiment was Claude-only.')
    manifest=choose(a)
    rr=[json.loads(line) for line in manifest.read_text().splitlines()]
    assert len(rr)==32 and {r['video'] for r in rr}=={f'video{i}' for i in range(49,81)}
    assert all(hashlib.sha256(r['prompt'].encode()).hexdigest()==r['sha256'] for r in rr)
    rr=[r for r in rr if not a.video or r['video']==a.video]
    if not rr:p.error('Unknown held-out video')
    if not a.execute:
        print(f'Plan: {a.model}, {a.backbone}, {a.method}, {len(rr)} prompts from {manifest.name}. No calls made.')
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
    dec=restore_decoder() if a.method=='scores_then_viterbi' else None
    a.out.mkdir(parents=True,exist_ok=False)
    base=VITERBI if a.method.startswith('viterbi_then') else BASE
    rank=[]
    with (a.out/'replies.jsonl').open('x') as log:
        for r in rr:
            v,n=r['video'],r['seconds']
            try:
                text,ni,no,stop,used=predict(r['prompt'],r)
            except (RuntimeError,ValueError,IndexError) as e:
                if a.model in HOSTED or a.method!='objects' or not any(s in str(e).lower() for s in ('out of memory','position id','sequence length','maximum context','index out of range')):raise
                adapter.torch.cuda.empty_cache()
                text,ni,no,stop,used='',0,0,'model_context_or_memory_limit',a.model
            with np.load(ROOT/base[a.backbone]/(v+'.npz'),allow_pickle=False) as f:
                raw=f['phase_pred'][:n]; probs=f['phase_probs'][:n]
            try:z=output(text,n);ok=True
            except (ValueError,TypeError,KeyError):z=raw.copy();ok=False
            if dec is not None:
                dx=np.flatnonzero(z!=raw)
                x=np.log(np.maximum(probs,1e-8)).astype(float)
                x[dx,z[dx]]+=math.log(2);z=dec(x)
            log.write(json.dumps(dict(video=v,sha256=r['sha256'],response=text,model=used,valid=ok,input_tokens=ni,output_tokens=no,stop=stop))+'\n')
            log.flush()
            np.savez_compressed(a.out/(v+'.npz'),phase_pred=z)
            g=np.loadtxt(ROOT/'reference/labels'/(v+'.csv'),delimiter=',',dtype=int,skiprows=1,ndmin=2)[:n]
            assert np.array_equal(g[:,0],np.arange(n))
            g=g[:,1];prec,rec,j,_=_phase_prj(g,z)
            rank.append([v,ok,*[100*t for t in ((g==z).mean(),j,prec,rec)]])
    with (a.out/'metrics.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['video','usable','accuracy','jaccard','precision','recall']);w.writerows(rank)

if __name__=='__main__':main()
