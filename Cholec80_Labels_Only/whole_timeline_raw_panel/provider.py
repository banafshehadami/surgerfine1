"""Call the three official APIs using the fixed prediction-only prompt manifest, then reuse the scorer."""
import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import urllib.error
import urllib.request

EK = {"openai":"OPENAI_API_KEY", "claude":"ANTHROPIC_API_KEY", "gemini":"GEMINI_API_KEY"}
URL = {"openai":"https://api.openai.com/v1/responses",
       "claude":"https://api.anthropic.com/v1/messages",
       "gemini":"https://generativelanguage.googleapis.com/v1beta/interactions"}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def wire(provider, model, key, prompt, limit):
    h={"Content-Type":"application/json"}
    if provider=="openai":
        h["Authorization"]="Bearer "+key
        body={"model":model,"input":prompt,"store":False,"tools":[],"max_output_tokens":limit}
    elif provider=="claude":
        h.update({"Authorization":"Bearer "+key,"anthropic-version":"2026-10-21"})
        body={"model":model,"messages":[{"role":"user","content":prompt}],"max_tokens":limit,"output_config":{'effort': 'low', 'format': {'type': 'json_schema', 'schema': {'type': 'object', 'additionalProperties': False, 'required': ['edits'], 'properties': {'edits': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'properties': {'id': {'type': 'integer'}, 'phase': {'type': 'integer'}}, 'required': ['id', 'phase']}}}}}},"thinking":{"type":"adaptive"}}
    else:
        h.update({"x-goog-api-key":key,"Api-Revision":"2026-05-20"})
        body={"model":model,"input":prompt,"store":False,
              "generation_config":{"max_output_tokens":limit,"thinking_level":"low"}}
        body["response_format"]={'type': 'text', 'mime_type': 'application/json', 'schema': {'type': 'object', 'additionalProperties': False, 'required': ['edits'], 'properties': {'edits': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'properties': {'id': {'type': 'integer'}, 'phase': {'type': 'integer'}}, 'required': ['id', 'phase']}}}}}
    return h,body

def extract(provider, data):
    usage=data["usage"]
    if provider=="openai":
        chunks=[x["text"] for m in data.get("output",[]) if m.get("type")=="message"
                for x in m.get("content",[]) if x.get("type")=="output_text"]
        a,b=int(usage["input_tokens"]),int(usage["output_tokens"])
    elif provider=="claude":
        chunks=[x["text"] for x in data.get("content",[]) if x.get("type")=="text"]
        a=int(usage["input_tokens"])+int(usage.get("cache_read_input_tokens",0))+int(usage.get("cache_creation_input_tokens",0))
        b=int(usage["output_tokens"])
    else:
        chunks=[x["text"] for m in data.get("steps",[]) if m.get("type")=="model_output"
                for x in m.get("content",[]) if x.get("type")=="text"]
        a=int(usage["total_input_tokens"])
        b=int(usage.get("total_output_tokens") or 0)+int(usage.get("total_thought_tokens") or 0)
    return "".join(chunks),a,b

def credential(provider, path):
    name=EK[provider]
    if os.environ.get(name):
        return os.environ[name].strip()
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd) as f:
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077:
            raise SystemExit("Credential file does not have private permissions")
        for line in f:
            k,eq,v=line.strip().partition('=')
            if eq and k==name and v:
                return v
    raise SystemExit(f"Missing {name}; no request sent")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--provider",choices=EK,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--prompt-manifest","--qwen-log",dest="qwen_log",type=Path,required=True)
    p.add_argument("--openai-reasoning-effort",choices=("minimal","low","medium","high"))
    p.add_argument("--base",type=Path)
    p.add_argument("--labels",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--key-file",type=Path,default=Path.home()/".config/cholec-eval/provider-keys.txt")
    p.add_argument("--usd-in-per-million",type=Decimal,required=True)
    p.add_argument("--usd-out-per-million",type=Decimal,required=True)
    p.add_argument("--max-output-tokens",type=int,default=768)
    p.add_argument("--cap-usd",type=Decimal)
    p.add_argument("--no-cap",action="store_true")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.:-]+',a.model):
        p.error("model ID must not contain whitespace or paths")
    if a.max_output_tokens<=0 or any(not r.is_finite() or r<0 for r in (a.usd_in_per_million,a.usd_out_per_million)):
        p.error("invalid rates or limit")
    price=lambda n,m: (n*a.usd_in_per_million+m*a.usd_out_per_million)/Decimal(1000000)
    with a.qwen_log.open() as f:
        expected=[json.loads(line)["prompt"] for line in f if line.strip()]
    if not expected or any(not isinstance(x,str) or not x for x in expected):
        p.error("no valid matched prompts")
    # Reserve one token per UTF-8 byte plus wrapper margin, much more than the
    # anticipated input usage, and the entire specified maximum output.
    reserves=[price(len(x.encode())+256,a.max_output_tokens) for x in expected]
    total=sum(reserves)
    print(f"{len(expected)} matched prompts, conservative reservation ${total:.4f} for {a.provider}/{a.model}",flush=True)
    if not a.execute:
        return
    if not all([a.base,a.labels,a.out]) or (not a.no_cap and (a.cap_usd is None or not a.cap_usd.is_finite() or not 0< a.cap_usd or total>a.cap_usd)):
        p.error("execution requires the matched data paths and a cap covering the conservative reservation; no request sent")
    key=credential(a.provider,a.key_file)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():
        p.error("output directory already exists")
    opener=urllib.request.build_opener(NoRedirect)
    import refine_phases as evaluator
    def backend(unused_model):
        i=0
        spend=Decimal(0)
        def call(prompt):
            nonlocal i,spend
            if i>=len(expected) or prompt!=expected[i]:
                raise RuntimeError("Prompt does not match the fixed manifest; stopped before making another call")
            if not a.no_cap and spend+reserves[i]>a.cap_usd:
                raise RuntimeError("Budget reservation exceeded; no further calls")
            h,body=wire(a.provider,a.model,key,prompt,a.max_output_tokens)
            if a.provider=="openai" and a.openai_reasoning_effort:
                body["reasoning"]={"effort":a.openai_reasoning_effort}
            r=urllib.request.Request(URL[a.provider],headers=h,data=json.dumps(body).encode(),method="POST")
            try:
                with opener.open(r,timeout=120) as response:
                    data=json.load(response)
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"{a.provider} HTTP {e.code}; stopped without retry") from None
            except Exception:
                raise RuntimeError(f"{a.provider} connection or response error; stopped without retry") from None
            answer,n,m=extract(a.provider,data)
            cost=price(n,m)
            spend+=cost
            ledger.write(json.dumps({"request":i,"sha256":hashlib.sha256(prompt.encode()).hexdigest(),
                "model":data.get("model",a.model),"stop_reason":data.get("stop_reason",data.get("status")),"input_tokens":n,"output_tokens":m,"recorded_usd":str(cost),
                "response":answer})+"\n")
            ledger.flush()
            i+=1
            if not a.no_cap and (spend>a.cap_usd or cost>reserves[i-1]):
                raise RuntimeError("Billed usage exceeded budget assumptions; stopped")
            return answer
        return call
    os.umask(0o077)
    ledgerpath=a.out.with_suffix(".api.jsonl")
    with ledgerpath.open("x") as ledger:
        evaluator.local_model=backend
        sys.argv=[sys.argv[0],"--base",str(a.base),"--labels",str(a.labels),"--model",a.model,"--out",str(a.out)]
        evaluator.main()
        assert sum(1 for line in ledgerpath.open() if line.strip())==len(expected), "Unmatched prompt coverage"

if __name__=="__main__":
    main()
