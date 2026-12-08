# HMM + segment VLM refinement (Banafsheh Adami's part)

**What this folder is:** HMM + segment VLM refinement (Qwen2.5-VL 3B / 7B 4-bit with labelled reference frames),
ResNet-50 + causal MS-TCN backbone, baselines (median, mode, HMM), bootstrap tests, ablations and the explanation
audit. Author: Banafsheh Adami.

Part of the team project "Can Language Models Improve Surgical Phase Prediction? Training-Free LLM and VLM
Refinement on Cholec80" (Banafsheh Adami, Qingyang Liu, Shajedul Hasan Arman; CAP 5516, UCF, Fall 2026).

A frozen vision-language model (Qwen2.5-VL) reviews the doubtful segments of a surgical-phase
timeline (ResNet-50 + causal MS-TCN, smoothed with an HMM). For each segment it gets frames from the
segment, one labelled reference frame per candidate phase (from training videos), the surrounding
timeline, the model's confidences and the workflow rules. It must pick one of the candidate phases, and a
validator checks the answer before it is applied. No model is trained or fine-tuned for the refinement.

## Main result (test videos 49-80, on top of HMM)

| Method | Acc | Edit | F1@25 |
|---|---|---|---|
| HMM | 90.8 | 68.1 | 78.6 |
| HMM + VLM (Qwen2.5-VL-7B, 4-bit) + 1 reference frame per phase | 91.0 | 79.5 | 87.2 |
| Difference (paired bootstrap over 32 test videos) | +0.17 [-1.13, +1.48], p = 0.80 | +11.4 [5.7, 16.8], p < 0.001 | +8.6 [5.2, 12.0], p < 0.001 |

Edit and F1@25 gains are significant (also after Bonferroni over 4 metrics); the accuracy gain is not.
The mode filter is still the most accurate method (91.7). All tables: `results/` (`main_vs_hmm.md`,
`paired_bootstrap.md`, `ablations.md`, `val_improve.md`).

**Explanation audit** (`runs/vlm_hmm/audit.csv`, `runs/vlm7b_ref1_hmm/audit.csv`): the VLM's evidence text
matches the frames ("yes" / "yes or partial") in 41% / 69% of rows for the 3B model and 35% / 70% for the
7B primary model (first pass, not yet checked by a second person).

## Setup

```bash
conda create -n surg python=3.11 -y && conda activate surg
pip install -r requirements.txt
bash tests/test_pipeline.sh          # ~1 min smoke test on synthetic data, no dataset needed
```

**Data:** download Cholec80 yourself from the official source (CAMMA, https://camma.unistra.fr/datasets/;
license CC BY-NC-SA, it is not included here) and put it at `~/datasets/cholec80`:
`videos/videoXX.mp4`, `phase_annotations/videoXX-phase.txt`, `tool_annotations/videoXX-tool.txt`.
Another location: `export CHOLEC80=/your/path`. Paths are set in `jobs/env.sh`.

## Running

The jobs run as SLURM scripts (`sbatch jobs/01_base.slurm`) or directly (`bash jobs/01_base.slurm`).

| Job | What it does |
|---|---|
| `jobs/01_base.slurm` | 1-fps frames, ResNet-50, TCN, classical baselines (median, mode, HMM, ...). ~3-5 h on one GPU |
| `jobs/02_pilot.slurm` | VLM pilot on 2 validation videos; read its output before job 03 |
| `jobs/03_vlm.slurm` | all VLM runs, ablations and tables (`run_all.sh`); resumable |
| `jobs/04_val_improve.sh`, `jobs/05_test_improve.sh` | 7B 4-bit and reference-frame variants on validation, then the test runs with settings fixed on validation (main result above) |

Split: videos 1-40 train, 41-48 validation, 49-80 test. `runs/vlm_cache.jsonl` holds the raw VLM replies used for the reported results.
Cache keys include absolute frame paths, so a rerun from a different folder queries the model again.
`python scripts/paired_bootstrap.py` produces the significance tests.

## Layout

```
surgrefine/  package: labels and splits, models, baselines, metrics, refiner (triggers, prompt, validator), VLM backends
scripts/     data preparation, training, refinement, evaluation, tables and figures
jobs/        the job scripts above;  run_all.sh  every experiment in order
tests/       synthetic data + end-to-end smoke test
results/     result tables (.md / .csv)
runs/        per-run config.json, summary.json, queries.jsonl, audit sheets; vlm_cache.jsonl = the raw VLM replies used for the reported results
```
