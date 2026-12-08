import csv, hashlib, json, os, sys, time, urllib.error, urllib.request
from pathlib import Path
import numpy as np
from runner import SCHEMA,output
from adapters import Open
import provider
from surgrefine.metrics import _phase_prj

root=Path.cwd()
work=root/"object_cues_full"
pilot=root/"object_cues_pilot"
val=root/"validation_41_48"
panels={True:val/"raw_panel",False:root/"whole_timeline_raw_panel"}
model=sys.argv[1]
checkpoint=sys.argv[2] if len(sys.argv)>2 else None
out=work/model
out.mkdir(exist_ok=True)
keys=("accuracy","jaccard","precision","recall")
hosts={"openai":"gpt-6.2-sol","claude":"claude-sonnet-5-5","gemini":"gemini-3.1-pro-preview"}

def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def load(p):return [json.loads(l) for l in p.read_text().splitlines()]
def suffix_tool(bits,names):
    n=len(bits)
    pts=np.r_[0,np.flatnonzero(bits[1:]!=bits[:-1])+1,n]
    runs=[[int(b-a),int(bits[a])] for a,b in zip(pts[:-1],pts[1:],strict=True)]
    assert np.array_equal(np.repeat([m for _,m in runs],[d for d,_ in runs]),bits)
    return ("\nAdditional evidence from an independent image detector. It can miss, confuse, or hallucinate tools. "
            "Do not infer that a tool is absent just because it was not detected. "
            "Use these as soft evidence, not phase labels. Tool names and their bit values: "+
            json.dumps(dict(zip(names,[1<<i for i in range(len(names))])))+
            ". Timeline starts at second 0. Each pair is [number of consecutive seconds, sum of bit values for detected tools]; 0 means none detected. "
            "Example: [3,24] means Grasper and Hook were detected for 3 seconds. "
            "Tool timeline: "+json.dumps(runs,separators=(",",":")))
def suffix_anatomy(fractions,classes):
    def intervals(a):
        return np.flatnonzero(np.diff(np.r_[False,a,False].astype(np.int8))).reshape(-1,2).tolist()
    det={classes[i]:intervals(fractions[:,i]>=.005) for i in range(1,13) if i not in (5,9)}
    return ("\nPredicted anatomy and tissue cues from an independent segmenter. "
            "These predictions may be wrong or miss small structures. Each named structure lists its visible time ranges [start_second, end_second), with the end excluded and the video starting at second 0. A structure is listed for a second when its predicted mask covers at least 0.5% of the frame. Empty ranges mean not detected, not absent. Use these as soft visual evidence only. "
            "Segmentation-derived timeline: "+json.dumps(det,separators=(",",":")))
def cues(v,n):
    i=int(v[-2:])
    d=pilot/"run-415869" if i in (46,47,48) else work/"yolo"
    t=pilot/"anatomy-run-415871" if i in (46,47) else work/"anatomy"
    with np.load(d/f"{v}.npz",allow_pickle=False) as a:
        np.testing.assert_array_equal(a["seconds"],np.arange(n))
        names=a["tools"].tolist()
        bits=(a["confidence"]>0).astype(np.int64) @ (1<<np.arange(len(names)))
        x=suffix_tool(bits,names)
    with np.load(t/f"{v}-anatomy.npz",allow_pickle=False) as a:
        np.testing.assert_array_equal(a["seconds"],np.arange(n))
        return x+suffix_anatomy(a["pixel_fractions"],a["classes"].tolist())

def records():
    rs=[]
    for valid,panel in panels.items():
        for bb in ("mamba","tcn"):
            for r in load(panel/f"{bb}-scores-prompts.jsonl"):
                assert sha(r["prompt"])==r["sha256"]
                msg=r["prompt"]+cues(r["video"],r["seconds"])
                rs.append(dict(video=r["video"],bb=bb,n=r["seconds"],phase_sha=r["sha256"],prompt=msg,sha256=sha(msg),validation=valid))
    assert len(rs)==80
    assert sum(r["n"] for r in rs)==196388
    exact={(r["video"],r["backbone"]):r["sha256"] for r in load(pilot/"anatomy-run-415871/refinement.jsonl")}
    for r in rs:
        if (r["video"],r["bb"]) in exact:
            assert r["sha256"]==exact[r["video"],r["bb"]],("pilot mismatch",r["video"],r["bb"])
    return sorted(rs,key=lambda r:(r["video"],r["bb"]))

def hosted(r):
    name=hosts[model]
    h,b=provider.wire(model,name,key,r["prompt"],8192)
    if model=="openai":
        b["text"]={"format":{"type":"json_schema","name":"phase_timeline","strict":True,"schema":SCHEMA}}
        b["reasoning"]={"effort":"low"}
    elif model=="claude":b["output_config"]["format"]["schema"]=SCHEMA
    else:b["response_format"]["schema"]=SCHEMA
    req=urllib.request.Request(provider.URL[model],headers=h,data=json.dumps(b).encode(),method="POST")
    with pending.open("x") as f:
        f.write(r["sha256"]+"\n");f.flush();os.fsync(f.fileno())
    for attempt in range(6):
        try:
            with opener.open(req,timeout=240) as f:d=json.load(f)
            break
        except urllib.error.HTTPError as e:
            if e.code!=429:
                if e.code in (400,401,403,404,422):pending.unlink(missing_ok=True)
                raise RuntimeError(f"{model} HTTP {e.code}") from None
            if attempt==5:
                pending.unlink(missing_ok=True)
                raise RuntimeError(f"{model} still rate limited after retries") from None
            delay=e.headers.get("Retry-After","")
            delay=max(15,min(180,int(delay))) if delay.isdigit() else min(15*2**attempt,180)
            print("HTTP 429, backoff",delay,flush=True);time.sleep(delay)
        except (OSError,ValueError):
            raise RuntimeError("Ambiguous request; stopped without retry") from None
    text,ni,no=provider.extract(model,d)
    return text,ni,no,d.get("stop_reason",d.get("status")),d.get("model",name)

def score(records,responses):
    rows=[]
    for r in records:
        v,bb,n=r["video"],r["bb"],r["n"]
        resp=responses[v,bb]
        if r["validation"]:
            source=val/("raw-input" if bb=="mamba" else "tcn-input")
            labels=Path.home()/"week1-2_predictions_metrics/labels"
        else:
            source=root/("results-414951" if bb=="mamba" else "tcn_gpt/tcn-input")
            labels=root/"reference/labels"
        with np.load(source/f"{v}.npz",allow_pickle=False) as f:y=f["phase_pred"][:n]
        g=np.loadtxt(labels/f"{v}.csv",delimiter=",",skiprows=1,dtype=int,ndmin=2)[:n]
        assert np.array_equal(g[:,0],np.arange(n))
        g=g[:,1]
        try:z=output(resp["response"],n); valid=True
        except (ValueError,TypeError,KeyError):z=y.copy();valid=False
        control=None
        panel=panels[r["validation"]]
        for p in sorted(panel.glob(f"{model}-{bb}-scores-[0-9]*"),reverse=True):
            f=p/"queries.jsonl"
            if not f.is_file():continue
            q=load(f)
            if len(q)!=(8 if r["validation"] else 32):continue
            seen=[x for x in q if x["video"]==v and x.get("sha256")==r["phase_sha"]]
            if len(seen)==1 and (p/f"{v}.npz").is_file():
                with np.load(p/f"{v}.npz",allow_pickle=False) as a: cp=a["phase_pred"]
                if cp.shape!=(n,):continue
                control=(cp,seen[0]["valid"],p.name)
                break
        split="heldout49-80" if not r["validation"] else "clean46-47" if v in ("video46","video47") else "cue_overlap"
        for arm,p,ok,provenance in [("raw",y,True,source.name),("objects",z,valid,model)]+([("phase_only",*control)] if control else []):
            prec,rec,j,_=_phase_prj(g,p)
            rows.append(dict(video=v,backbone=bb,split=split,arm=arm,seconds=n,valid=ok,source=provenance,changed=int((p!=y).sum()),fixes=int(((p==g)&(y!=g)).sum()),breaks=int(((p!=g)&(y==g)).sum()),**dict(zip(keys,100*np.array([(p==g).mean(),j,prec,rec])))))
    path=out/"phase_scores.csv"
    with path.with_suffix(".tmp").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    path.with_suffix(".tmp").replace(path)
    for split in ("heldout49-80","clean46-47","cue_overlap","all41-80"):
        for bb in ("mamba","tcn"):
            for arm in ("raw","phase_only","objects"):
                s=[p for p in rows if p["backbone"]==bb and p["arm"]==arm and (split=="all41-80" or p["split"]==split)]
                if s:print("SUMMARY",split,bb,arm,len(s),sum(x["valid"] for x in s),[round(float(np.mean([x[k] for x in s])),4) for k in keys],flush=True)

rec=records()
if model=="preflight":
    print("Verified 80 cue-augmented prompts and exact pilot hashes; max characters",max(map(lambda r:len(r["prompt"]),rec)),flush=True)
    sys.exit(0)
f=out/"replies.jsonl"
hard={(r["video"],r["bb"]):r for r in load(f)} if f.exists() else {}
if len(hard)==80:
    score(rec,hard)
    sys.exit(0)
pending=out/"request.pending"
if pending.exists():
    assert pending.read_text().strip() in {x["sha256"] for x in hard.values()}, "unsure whether last request returned; not replaying"
    pending.unlink()
if checkpoint:
    adapter=Open(model,checkpoint)
else:
    key=provider.credential(model,Path.home()/".config/cholec-eval/provider-keys.txt")
    opener=urllib.request.build_opener(provider.NoRedirect,urllib.request.ProxyHandler({}))
prior={}
if model=="openai":
    prior={(x["video"],x["backbone"]):x for x in load(pilot/"gpt-object-run-415872/replies.jsonl") if x["arm"]=="phase_tools_anatomy"}
elif model=="qwen3-vl-4b":
    prior={(x["video"],x["backbone"]):x for x in load(pilot/"anatomy-run-415871/refinement.jsonl")}
with f.open("a") as log:
    for r in rec:
        v,bb=r["video"],r["bb"]
        k=(v,bb)
        if k in hard:
            assert r["sha256"]==hard[k]["sha256"]
            continue
        old=prior.get(k)
        if old:
            assert r["sha256"]==old["sha256"]
            text,ni,no,stop,used=(old["response"],old["input_tokens"],old["output_tokens"],old["stop"],old["model"])
        elif checkpoint:
            try:
                text,ni,no,stop,used=adapter.predict(r["prompt"],r)
            except (RuntimeError,ValueError,IndexError) as e:
                msg=str(e).lower()
                if not any(s in msg for s in ("out of memory","position id","sequence length","maximum context","index out of range")):raise
                adapter.torch.cuda.empty_cache()
                text,ni,no,stop,used="",0,0,"model_context_or_memory_limit",model
        else:text,ni,no,stop,used=hosted(r)
        q=dict(video=v,bb=bb,sha256=r["sha256"],model=used,response=text,input_tokens=ni,output_tokens=no,stop=stop,reused=bool(old))
        log.write(json.dumps(q)+"\n");log.flush();os.fsync(log.fileno())
        if not checkpoint and not old:pending.unlink()
        hard[k]=q
        print(model,v,bb,len(hard),ni,no,stop,flush=True)
assert len(hard)==80
score(rec,hard)
