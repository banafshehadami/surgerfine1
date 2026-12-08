import csv, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

root=Path.cwd()
val=root/"validation_41_48"
base=root/"object_cues_pilot/run-415869"
out=Path(sys.argv[2])
out.mkdir(exist_ok=False) if sys.argv[1]=="predict" else None
videos=tuple(f"video{i}" for i in range(41,81) if i not in (46,47))
classes=["Background","Abdominal wall","Liver","Gastrointestinal tract","Fat","Grasper","Connective tissue","Blood","Cystic duct","L-hook electrocautery","Gallbladder","Hepatic vein","Liver ligament"]
anatomy=[j for j in range(1,13) if j not in (5,9)]
h=json.loads((val/"horizon.json").read_text())["seconds_per_video"]

h.update({r["video"]:r["seconds"] for r in map(json.loads,(root/"whole_timeline_raw_panel/mamba-scores-prompts.jsonl").read_text().splitlines())})

def infer(weight):
    import torch
    from torchvision.models.segmentation import deeplabv3_resnet50
    torch.set_num_threads(2)
    model=deeplabv3_resnet50(weights=None,weights_backbone=None)
    model.classifier[4]=torch.nn.Conv2d(256,13,kernel_size=1)
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    model=model.cuda().eval()
    with zipfile.ZipFile(root/"datasets/Cholec80_frames_videos_41-80_1fps.zip") as z, torch.inference_mode():
        for v in videos:
            rows=[]
            for a in range(0,h[v],12):
                ims=[]
                for t in range(a,min(a+12,h[v])):
                    with Image.open(io.BytesIO(z.read(f"frames/{v}/{t:06d}.jpg"))) as im:
                        ims.append(np.array(im.convert("RGB").resize((427,240),Image.Resampling.BILINEAR)))
                inp=torch.from_numpy(np.stack(ims)).to("cuda",torch.float32).permute(0,3,1,2)/255.
                pred=model(inp)["out"].argmax(dim=1).cpu().numpy()
                cnt=np.stack([np.count_nonzero(pred==c,axis=(1,2)) for c in range(13)],axis=1)
                rows.append(cnt / (240*427))
            fractions=np.concatenate(rows).astype(np.float32)
            assert fractions.shape==(h[v],13) and np.allclose(fractions.sum(1),1)
            np.savez_compressed(out/f"{v}-anatomy.npz",seconds=np.arange(h[v]),pixel_fractions=fractions,classes=classes)
            print(v,"seconds",h[v],"detected anatomy (seconds)",{classes[i]:int((fractions[:,i]>=.005).sum()) for i in anatomy},flush=True)

if __name__=="__main__": infer(sys.argv[3])
