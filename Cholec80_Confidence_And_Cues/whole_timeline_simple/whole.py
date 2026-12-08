import argparse,csv,hashlib,json,re,ssl,urllib.error,urllib.request
from pathlib import Path
import numpy as np
from surgrefine.metrics import phase_metrics
from surgrefine.predictions import segments
import provider
PHASES=["Preparation","Calot triangle dissection","Clipping and cutting","Gallbladder dissection","Gallbladder packaging","Cleaning/coagulation","Gallbladder retraction"]
bb={"mamba":Path("../results-414951"),"tcn":Path("../tcn_gpt/tcn-input")}
modes=("labels","scores")
def data(backbone):
    p=bb[backbone]
    rows=list(csv.DictReader((p/"per_video.csv").open()))
    lengths={r["video"]:int(r["frames_scored"]) for r in rows if backbone=="tcn" or r["method"]=="SurgicalMamba"}
    assert len(lengths)==32 and sum(lengths.values())==76757
    for i in range(49,81):
        v=f"video{i}";n=lengths[v]
        with np.load(p/f"{v}.npz",allow_pickle=False) as a: y,pr=a["phase_pred"][:n],a["phase_probs"][:n]
        assert pr.shape==(n,7) and y.shape==(n,) and np.all(np.isfinite(pr)) and np.array_equal(pr.argmax(1),y)
        yield v,y,pr
def inputs(y,p,mode):
    r=[]
    for c,a,b in segments(y):
        c,a,b=map(int,(c,a,b));d=dict(phase=c,seconds=b-a)
        if mode=="scores":
            scores=p[a:b].mean(0)
            alt=max((j for j in range(7) if j!=c),key=lambda j:float(scores[j]))
            d.update(score_pct=round(100*float(scores[c]),1),alternative_phase=alt,alternative_score_pct=round(100*float(scores[alt]),1))
        r.append(d)
    assert sum(d["seconds"] for d in r)==len(y)
    ref=np.repeat([d["phase"] for d in r],[d["seconds"] for d in r]); assert np.array_equal(ref,y)
    return r
def prompt(y,p,mode):
    basics=("Correct this predicted surgical phase sequence. Keep a segment unless the evidence supports a change. "
            "You may relabel, merge or split segments. Phases can recur or be skipped. "
            "Return the full timeline, from the start, as JSON with a segments list. "
            "Each segment has phase (integer ID) and seconds (positive integer duration). "
            f"The durations must add up to exactly {len(y)} seconds, with no gaps or overlaps. "
            "Phase IDs 0–6 in order: "+json.dumps(PHASES)+".\n")
    if mode=="scores":
        basics+="The scores are percentages averaged over each original segment. The alternative is its highest-scoring other phase. Do not return scores.\n"
    return basics+"Predicted timeline: "+json.dumps(inputs(y,p,mode),separators=(",",":"))
def unique(items):
    d={}
    for k,v in items:
        if k in d: raise ValueError("duplicate JSON key")
        d[k]=v
    return d
def output(raw,n):
    r=json.loads(raw,object_pairs_hook=unique)
    if type(r)!=dict or set(r)!={"segments"} or type(r["segments"])!=list or not r["segments"]: raise ValueError("schema")
    phase=[];duration=[]
    for s in r["segments"]:
        if type(s)!=dict or set(s)!={"phase","seconds"} or type(s["phase"])!=int or type(s["seconds"])!=int or not 0<=s["phase"]<7 or not 1<=s["seconds"]<=n: raise ValueError("invalid segment")
        phase.append(s["phase"]); duration.append(s["seconds"])
    if sum(duration)!=n: raise ValueError("wrong timeline length")
    return np.repeat(phase,duration).astype(np.int64,copy=False)
SCHEMA={"type":"object","additionalProperties":False,"required":["segments"],"properties":{"segments":{"type":"array","items":{"type":"object","additionalProperties":False,"required":["phase","seconds"],"properties":{"phase":{"type":"integer"},"seconds":{"type":"integer"}}}}}}
def prepare():
    for name in bb:
        d=list(data(name))
        for mode in modes:
            lines=[]
            for v,y,p in d:
                text=prompt(y,p,mode)
                lines.append(dict(video=v,seconds=len(y),n_segments=len(segments(y)),prompt=text,sha256=hashlib.sha256(text.encode()).hexdigest()))
            f=Path(name+"-"+mode+"-prompts.jsonl")
            content="".join(json.dumps(x)+"\n" for x in lines)
            if f.exists(): assert f.read_text()==content
            else: f.write_text(content)
            print(name,mode,len(lines),"largest input segments/chars",max(x["n_segments"] for x in lines),max(len(x["prompt"]) for x in lines))
    valid='{"segments":[{"phase":0,"seconds":2},{"phase":1,"seconds":1}]}'
    assert output(valid,3).tolist()==[0,0,1]
    for fake in (valid.replace('"seconds":2','"seconds":3'),valid.replace('"seconds":2','"seconds":true'),valid.replace('"phase":0','"phase":0,"phase":1')):
        try: output(fake,3)
        except ValueError: continue
        raise AssertionError(fake)
def main():
    a=argparse.ArgumentParser();a.add_argument("backbone",choices=bb);a.add_argument("mode",choices=modes);a.add_argument("out",type=Path); a=a.parse_args()
    record=[json.loads(l) for l in Path(f"{a.backbone}-{a.mode}-prompts.jsonl").read_text().splitlines()]
    assert len(record)==32 and sum(x["seconds"] for x in record)==76757
    model="claude-sonnet-5-5"
    key=provider.credential("claude",Path.home()/".config/cholec-eval/provider-keys.txt")
    opener=urllib.request.build_opener(provider.NoRedirect)
    a.out.mkdir(exist_ok=False)
    rows=[];requests=0
    with (a.out/"queries.jsonl").open("x") as log:
        for planned,(v,y,p) in zip(record,data(a.backbone),strict=True):
            message=prompt(y,p,a.mode);n=len(y)
            assert (v,n,message,hashlib.sha256(message.encode()).hexdigest())==(planned["video"],planned["seconds"],planned["prompt"],planned["sha256"])
            headers,body=provider.wire("claude",model,key,message,8192)
            body["output_config"]["format"]["schema"]=SCHEMA
            req=urllib.request.Request(provider.URL["claude"],headers=headers,data=json.dumps(body).encode(),method="POST")
            try:
                with opener.open(req,timeout=150) as resp: raw=json.load(resp)
            except urllib.error.HTTPError as e: raise RuntimeError(f"Claude HTTP {e.code} after {requests} completed requests; stopped without retry") from None
            except (OSError,ValueError): raise RuntimeError(f"Claude response error after {requests} completed requests; stopped without retry") from None
            answer,ni,no=provider.extract("claude",raw)
            try: z=output(answer,n);error=None
            except (ValueError,TypeError,KeyError) as e: z=y.copy();error=str(e)
            log.write(json.dumps(dict(video=v,sha256=planned["sha256"],model=raw.get("model",model),response=answer,valid=error is None,error=error,stop_reason=raw.get("stop_reason"),input_tokens=ni,output_tokens=no))+"\n")
            log.flush()
            np.savez_compressed(a.out/f"{v}.npz",phase_pred=z)
            # Reference is read only after decoding and is never in a prompt.
            g=np.loadtxt(Path("../reference/labels")/f"{v}.csv",delimiter=",",dtype=int,skiprows=1,ndmin=2)[:n]
            assert np.array_equal(g[:,0],np.arange(n))
            gt=g[:,1]
            for arm,pp in (("raw",y),("llm",z)):
                met=phase_metrics(gt,pp)
                rows.append(dict(video=v,arm=arm,frames=n,acc=met["acc"],jacc=met["jacc"],f1_50=met["f1@50"],
                                 changes=int((pp!=y).sum()),fixes=int(((pp==gt)&(y!=gt)).sum()),
                                 breaks=int(((pp!=gt)&(y==gt)).sum()),valid=int(error is None)))
            requests+=1
            print(a.backbone,a.mode,f"{requests}/32",v,"valid",error is None,flush=True)
    with (a.out/"per_video.csv").open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    d={}
    for arm in ("raw","llm"):
        rr=[r for r in rows if r["arm"]==arm];assert sum(r["frames"] for r in rr)==76757
        d[arm]={**{k:float(np.mean([r[k] for r in rr])) for k in ("acc","jacc","f1_50")},**{k:sum(r[k] for r in rr) for k in ("changes","fixes","breaks")}}
    summary=dict(backbone=a.backbone,mode=a.mode,model=model,n_videos=32,total_seconds=76757,valid=sum(r["valid"] for r in rows if r["arm"]=="llm"),results=d)
    (a.out/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)
if __name__=="__main__":
    import sys
    if sys.argv[1:]==["prepare"]: prepare()
    else: main()
