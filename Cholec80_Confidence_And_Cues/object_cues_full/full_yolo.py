import csv, hashlib, json, os, re, sys, zipfile
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
VIDEOS = [f"video{i}" for i in range(41,81) if i not in (46,47,48)]
WINDOW = 5
TOOL_NAMES = ["Bag", "Bipolar", "Clipper", "Grasper", "Hook", "Irrigator", "Scissors"]
OUTPUT = Path(sys.argv[2])
OUTPUT.mkdir(exist_ok=True)
VAL = ROOT / "validation_41_48"
HORIZON = json.loads((VAL / "horizon.json").read_text())["seconds_per_video"]
HORIZON.update({r["video"]:r["seconds"] for r in map(json.loads,(ROOT/"whole_timeline_raw_panel/mamba-scores-prompts.jsonl").read_text().splitlines())})
CUT = 0.25

def safe_read(path):
    import torch
    # Deserialize only primitive state and tensors. Archived modules are replaced
    # by inert records; no classes from the checkpoint or original graph execute.
    class Record: pass
    names = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    safe = []
    for name in names:
        if re.fullmatch(r'(ultralytics\.nn\.(tasks|modules(\.[a-z_]+)?)|torch\.nn\.modules\.[a-z_]+)\.[A-Za-z0-9_]+', name):
            safe.append((Record, name))
        elif name == '__builtin__.set':
            safe.append((set,name))
        else:
            raise ValueError(f'unrecognized pickle symbol: {name}')
    with torch.serialization.safe_globals(safe):
        cp = torch.load(path, map_location="cpu", weights_only=True)["model"]
    def weights(node, prefix=""):
        out = {}
        for group in ("_parameters", "_buffers"):
            for k,v in getattr(node,group,{}).items():
                if v is not None and k not in getattr(node,"_non_persistent_buffers_set",set()):
                    assert type(v) in (torch.Tensor, torch.nn.Parameter)
                    out[prefix+k] = v.detach()
        for k,v in getattr(node,"_modules",{}).items():
            if v is not None: out.update(weights(v,prefix+k+"."))
        return out
    names = [cp.names[i] for i in range(len(TOOL_NAMES))]
    assert set(names) == set(TOOL_NAMES), names
    return weights(cp), dict(enumerate(names))

def detect(checkpoint):
    import torch
    import cv2
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    assert torch.cuda.is_available()
    weights,names=safe_read(checkpoint)
    wrapper=YOLO("yolov8s.yaml")
    cfg=dict(wrapper.model.yaml)
    base=DetectionModel(cfg=cfg,ch=3,nc=len(names),verbose=False)
    base.load_state_dict(weights,strict=True)
    base.names=names
    wrapper.model=base
    with zipfile.ZipFile("datasets/Cholec80_frames_videos_41-80_1fps.zip") as archive:
        entries=set(archive.namelist())
        for vid in VIDEOS:
            n=HORIZON[vid]
            files=[f"frames/{vid}/{i:06d}.jpg" for i in range(n)]
            assert all(f in entries for f in files),(vid,n,[f for f in files if f not in entries][:6])
            rows=np.zeros((n,len(TOOL_NAMES)),np.float32)
            for l in range(0,n,16):
                imgs=[cv2.imdecode(np.frombuffer(archive.read(f),np.uint8),cv2.IMREAD_COLOR) for f in files[l:l+16]]
                assert all(im is not None for im in imgs)
                predictions=wrapper.predict(imgs,imgsz=640,conf=CUT,device=0,verbose=False,save=False,half=True)
                for j,p in enumerate(predictions):
                    for k,c in zip(p.boxes.cls.int().tolist(),p.boxes.conf.tolist(),strict=True):
                        idx=TOOL_NAMES.index(names[k])
                        rows[l+j,idx]=max(rows[l+j,idx],c)
            assert np.isfinite(rows).all()
            with (OUTPUT/f"{vid}.npz.tmp").open("xb") as f:np.savez_compressed(f,seconds=np.arange(n),tools=TOOL_NAMES,confidence=rows)
            (OUTPUT/f"{vid}.npz.tmp").rename(OUTPUT/f"{vid}.npz")
            print(vid,n,"per-tool detected seconds",np.count_nonzero(rows,axis=0).tolist(),flush=True)

if __name__=="__main__": detect(sys.argv[3])
