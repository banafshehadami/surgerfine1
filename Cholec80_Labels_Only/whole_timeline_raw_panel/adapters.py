import hashlib,json,os,re,time,urllib.error,urllib.request
from pathlib import Path
class Hosted:
    MODELS={"openai":"gpt-6.2-sol","gemini":"gemini-3.1-pro-preview"}
    def __init__(self,name,bb,mode):
        import provider
        self.p=provider
        self.name=name
        self.model_name=self.MODELS[name]
        self.key=provider.credential(name,Path.home()/".config/cholec-eval/provider-keys.txt")
        self.opener=urllib.request.build_opener(provider.NoRedirect,urllib.request.ProxyHandler({}))
        self.dir=Path(f'{name}-{bb}-{mode}-wire')
        self.dir.mkdir(exist_ok=True)
    def predict(self,message,planned):
        from runner import SCHEMA
        s=planned["sha256"]
        f=self.dir/(planned["video"]+".json")
        if f.exists():
            prev=json.loads(f.read_text())
            assert prev[0]==s
            return tuple(prev[1:])
        h,b=self.p.wire(self.name,self.model_name,self.key,message,8192)
        if self.name=="openai":
            b["text"]={"format":{"type":"json_schema","name":"phase_timeline","strict":True,"schema":SCHEMA}}
            b["reasoning"]={"effort":"low"}
        else: b["response_format"]["schema"]=SCHEMA
        req=urllib.request.Request(self.p.URL[self.name],headers=h,data=json.dumps(b).encode(),method="POST")
        pending=f.with_suffix(".pending")
        with pending.open("x") as mark: mark.write(s+"\n")
        for attempt in range(5):
            try:
                with self.opener.open(req,timeout=180) as out: d=json.load(out)
                break
            except urllib.error.HTTPError as e:
                if e.code==429:
                    dly=e.headers.get("Retry-After","")
                    if attempt<4:
                        wait=max(10,min(120,int(dly))) if dly.isdigit() else 10*2**attempt
                        print(self.name,"HTTP 429; retry after",wait,"seconds",flush=True)
                        time.sleep(wait)
                        continue
                    pending.rename(f.with_suffix(f".rejected-{os.environ['SLURM_JOB_ID']}"))
                raise RuntimeError(f"{self.name} HTTP {e.code}; stopped") from None
            except (OSError,ValueError): raise RuntimeError("Ambiguous network outcome; stopped without retry") from None
        txt,n,m=self.p.extract(self.name,d)
        row=(txt,n,m,d.get("stop_reason",d.get("status")),d.get("model",self.model_name))
        with f.with_suffix(".part").open("x") as out: json.dump((s,*row),out)
        os.replace(f.with_suffix(".part"),f)
        pending.unlink()
        return row
class Open:
    def __init__(self,name,checkpoint):
        import torch,xgrammar as xg
        from transformers import AutoModelForImageTextToText,AutoTokenizer,AutoProcessor
        from xgrammar.contrib.hf import LogitsProcessor
        from runner import SCHEMA
        self.torch=torch
        self.AutoProcessor=AutoProcessor
        self.Proc=LogitsProcessor
        self.name=self.model_name=name
        self.cp=checkpoint
        self.processor=None
        assert torch.cuda.is_available(),"Slurm allocation did not expose CUDA"
        assert torch.cuda.is_bf16_supported(),"BF16 GPU required for this matched run"
        torch.set_num_threads(2)
        self.tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
        if name.startswith("janus"):
            from janus_loader import load_text_branch,runpy
            self.model=load_text_branch(Path(checkpoint))
            self.template=runpy.run_path(str(Path.home()/ "Janus/janus/utils/conversation.py"))["get_conv_template"]
        else:
            self.model=AutoModelForImageTextToText.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,device_map={"":"cuda:0"}).eval()
        conf=getattr(self.model.config,"text_config",self.model.config)
        self.ctx=getattr(conf,"max_position_embeddings",262144)
        ti=xg.TokenizerInfo.from_huggingface(self.tok,vocab_size=conf.vocab_size)
        ns=self.model.generation_config.eos_token_id
        self.stop=list(dict.fromkeys((ns if isinstance(ns,list) else [] if ns is None else [ns])+list(ti.stop_token_ids)))
        self.grammar=xg.GrammarCompiler(ti,max_threads=1).compile_json_schema(json.dumps(SCHEMA),any_whitespace=False,any_order=True)
        print("Loaded",name,torch.cuda.get_device_name(),"context",self.ctx,flush=True)
    def render(self,prompt):
        if self.name.startswith("janus"):
            conv=self.template("deepseek")
            conv.set_system_message("")
            conv.append_message(conv.roles[0],prompt)
            conv.append_message(conv.roles[1],"")
            x=conv.get_prompt().strip()
            assert prompt in x
            return x
        kwargs=dict(tokenize=False,add_generation_prompt=True)
        if self.name.startswith("qwen3.5"): kwargs["enable_thinking"]=False
        opts=(prompt,[{"type":"text","text":prompt}])
        for content in opts:
            try:
                x=self.tok.apply_chat_template([{"role":"user","content":content}],**kwargs)
                if isinstance(x,str) and prompt in x:return x
            except (TypeError,ValueError,IndexError,KeyError): pass
        if self.processor is None: self.processor=self.AutoProcessor.from_pretrained(self.cp,local_files_only=True,trust_remote_code=False)
        x=self.processor.apply_chat_template([{"role":"user","content":opts[1]}],**kwargs)
        assert isinstance(x,str) and prompt in x
        return x
    def predict(self,message,planned):
        x=self.tok(self.render(message),return_tensors="pt",add_special_tokens=False).to("cuda:0")
        n=x["input_ids"].shape[-1]
        limit=min(8192,self.ctx-n)
        if limit<1: return "",n,0,"input_context_limit",self.model_name
        with self.torch.inference_mode():
            out=self.model.generate(**x,max_new_tokens=limit,do_sample=False,eos_token_id=self.stop,pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id,logits_processor=[self.Proc(self.grammar)])
        ids=out[0,n:].tolist()
        return self.tok.decode(ids,skip_special_tokens=True),n,len(ids),"max_tokens" if len(ids)==limit else "eos",self.model_name
