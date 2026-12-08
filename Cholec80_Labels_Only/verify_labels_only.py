"""Re-score the archived labels-only LLM replies and compare with results CSV."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'whole_timeline_raw_panel'),str(ROOT/'reference_code')]
from runner import output,prompt
from surgrefine.metrics import _phase_prj,f1_at_k
NAMES={'No LLM':'control','GPT-6.2 Sol':'openai','Claude Sonnet 5.5':'claude','Gemini 3.1 Pro Preview':'gemini'}
BACKS={'SurgicalMamba':'mamba','TCN':'tcn'}
METRICS=('Accuracy (%)','Jaccard (%)','Precision (%)','Recall (%)','F1@50 (%) - diagnostic only')

def readj(p):
    rs=[json.loads(l) for l in p.read_text().splitlines()]
    idx={r['video']:r for r in rs}
    assert len(rs)==len(idx)==32 and set(idx)=={f'video{i}' for i in range(49,81)},p
    return idx

def score(g,z):
    assert g.shape==z.shape and np.all((z>=0)&(z<7))
    p,r,j,_=_phase_prj(g,z)
    return [(g==z).mean()*100,j*100,p*100,r*100,f1_at_k(g,z,.50)]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write-csv',type=Path,help='Optional new path for the recomputed table')
    a=ap.parse_args()
    with (ROOT/'Cholec80_Labels_Only_Results.csv').open() as f:
        rd=csv.DictReader(f); fields=rd.fieldnames; rows=list(rd)
    assert len(rows)==40
    assert len({(r['Backbone'],r['LLM']) for r in rows})==40
    for bb in BACKS:
        assert sum(r['Backbone']==bb and r['LLM']!='No LLM' for r in rows)==19
    fixed={}
    for bb in BACKS.values():
        plan=readj(ROOT/'exact_prompts'/f'{bb}-labels.jsonl')
        assert sum(p['seconds'] for p in plan.values())==76757
        for v,p in plan.items():
            n=p['seconds']
            with np.load(ROOT/'inputs'/bb/(v+'.npz'),allow_pickle=False) as f:
                base=f['phase_pred'][:n]
            g=np.loadtxt(ROOT/'inputs/ground_truth'/(v+'.csv'),delimiter=',',dtype=int,skiprows=1,ndmin=2)[:n]
            assert np.array_equal(g[:,0],np.arange(n)) and base.shape==(n,)
            assert prompt(base,None,'labels')==p['prompt']
            assert hashlib.sha256(p['prompt'].encode()).hexdigest()==p['sha256']
            fixed[bb,v]=(base,g[:,1],p)
    generated=[]; count=usable=0; max_delta=0
    for r in rows:
        bb=BACKS[r['Backbone']]
        model=NAMES.get(r['LLM'],r['LLM'])
        raw=model=='control'
        if not raw: rr=readj(ROOT/'raw_outputs'/model/(bb+'.jsonl'))
        scores=[]; ok=0
        for v in [f'video{i}' for i in range(49,81)]:
            base,g,p=fixed[bb,v]
            z=base
            if not raw:
                q=rr[v]
                assert q['sha256']==p['sha256']
                try:z=output(q['response'],len(base)); flag=True
                except (ValueError,TypeError,KeyError):flag=False
                assert q['valid']==flag,(model,bb,v)
                ok+=int(flag);count+=1
            scores.append(score(g,z))
        avg=np.mean(scores,axis=0)
        for field,val in zip(METRICS,avg):
            d=abs(float(r[field])-val)
            if d>0.000000501:raise ValueError(f'{model} {bb} {field}: {d} percentage points')
            max_delta=max(max_delta,d)
        if not raw:
            assert ok==int(r['Usable LLM replies'])
            usable+=ok
        generated.append({**r,**{k:f'{x:.6f}' for k,x in zip(METRICS,avg)}})
    assert count==1216
    if a.write_csv:
        with a.write_csv.open('x') as f:
            w=csv.DictWriter(f,fields);w.writeheader();w.writerows(generated)
    print(f'PASS: {len(rows)} rows; {count} raw replies checked, {usable} usable; all metrics match at six decimals (max delta {max_delta:.3g} pp).')

if __name__=='__main__':main()
