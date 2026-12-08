from pathlib import Path
import torch,json
from transformers import LlamaForCausalLM, LlamaConfig
from safetensors import safe_open
import runpy

def load_text_branch(path):
    config=LlamaConfig(**json.loads((path/"config.json").read_text())["language_config"])
    # Use PyTorch SDPA; this pinned cluster environment has no FlashAttention2.
    config._attn_implementation = "sdpa"
    old=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model=LlamaForCausalLM(config)
    finally:
        torch.set_default_dtype(old)
    assembled={}
    prefix="language_model."
    safe=list(path.glob("model*.safetensors"))
    for fn in safe:
        with safe_open(str(fn),framework="pt",device="cpu") as f:
            assembled.update({k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix)})
    if not safe:
        files=sorted(path.glob("pytorch_model*.bin"))
        assert files
        for fn in files:
            z=torch.load(fn,map_location="cpu",weights_only=True,mmap=True)
            assembled.update({k[len(prefix):]:v for k,v in z.items() if k.startswith(prefix)})
            del z
    if config.tie_word_embeddings and "lm_head.weight" not in assembled:
        assembled["lm_head.weight"]=assembled["model.embed_tokens.weight"]
    model.load_state_dict(assembled,strict=True)
    del assembled
    return model.to("cuda:0").eval()

