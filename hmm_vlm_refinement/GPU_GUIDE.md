# Running on the GPU

Needs: one GPU with at least 24 GB (A100, L40, A6000, or a 3090/4090) for Qwen2.5-VL-7B.
With 16 GB (T4 or V100 on Colab), add `MODEL=Qwen/Qwen2.5-VL-3B-Instruct`.

## A. SLURM cluster (e.g. Newton)

```bash
# 1. copy the code and unzip it
scp surgrefine_project.zip <you>@<cluster>:~/ && ssh <you>@<cluster>
unzip surgrefine_project.zip -d surg && cd surg

# 2. environment (once)
module load anaconda3        # module name may differ: `module avail` to check
conda create -n surg python=3.11 -y && conda activate surg
pip install -r requirements.txt
bash tests/test_pipeline.sh  # 1 min check, should end with "OK"

# 3. edit jobs/env.sh: CHOLEC80 path + the env activation line

# 4. submit, one after the other
sbatch jobs/01_base.slurm                 # ~3-5 h: frames, ResNet, TCN, baselines
cat results/baselines_tcn.md              # sanity: TCN acc should be roughly 80-90%
sbatch jobs/02_pilot.slurm                # ~20 min: VLM on 2 videos
less logs/surg-pilot-*.out                # READ the decisions (see checklist below)
sbatch jobs/03_vlm.slurm                  # everything else; resubmit if it times out
```
Chain them without waiting: `sbatch --dependency=afterok:<jobid> jobs/02_pilot.slurm`.

## B. Google Colab (Pro is recommended for the A100 and longer sessions)

```python
from google.colab import drive; drive.mount('/content/drive')
!unzip -q /content/drive/MyDrive/surgrefine_project.zip -d /content/surg
%cd /content/surg
!pip install -q -r requirements.txt
# put prepared frames on Drive so you only extract once (~10 GB):
!python scripts/prepare_cholec80.py --root /content/drive/MyDrive/cholec80 --out /content/drive/MyDrive/surg_data
!ln -s /content/drive/MyDrive/surg_data data
!mkdir -p /content/drive/MyDrive/surg_runs && ln -s /content/drive/MyDrive/surg_runs runs
!python scripts/train_framenet.py --data data --out runs/base --epochs 4 --workers 2
!python scripts/train_tcn.py --base runs/base --data data
!python scripts/run_baselines.py --pred runs/base/pred_tcn --data data --out runs/bl_tcn
!python scripts/run_baselines.py --pred runs/base/pred_resnet --data data --out runs/bl_resnet
# pilot
!python scripts/refine.py --pred runs/base/pred_tcn --data data --out runs/pilot --backend hf \
    --videos video49 video50 --max-queries 10 --init runs/bl_tcn/hmm
!python scripts/show_queries.py runs/pilot --data data
# everything else (resumable, since runs/ is on Drive)
!VLM_ARGS="--backend hf --model Qwen/Qwen2.5-VL-7B-Instruct" bash run_all.sh
```
Reading frames from Drive is slow. For training, copy `data/` to `/content` first (`cp -r`) and pass `--data /content/data`.

## Pilot checklist (before the full run)
- `invalid:*` should be rare. Many `bad_json` or `not_candidate` errors mean the prompt needs work.
- **harmful** should be much rarer than **helpful**. If not, raise `--threshold` (e.g. 0.7) or `--min-len`.
- Do the `evidence` sentences mention things that are actually in the frames? Open a few image paths and check.
- Time per query: (seconds in summary.json) / (queries). Multiply by about 30 videos × 60 queries × 12 runs to estimate the full job. If that is too long, reduce `--max-queries`, drop some ablations in `run_all.sh`, or use vLLM (`--backend openai`, see README).

## What to send back for the report
`results/*.md`, `runs/*/summary.json`, `runs/vlm_hmm/audit.csv` (after filling it in), and the training logs.
