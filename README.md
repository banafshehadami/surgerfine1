# Can Language Models Improve Surgical Phase Prediction? Training-Free LLM and VLM Refinement on Cholec80

CAP 5516 team project. Banafsheh Adami, Qingyang Liu, Shajedul Hasan Arman, University of Central Florida.

This repository contains the HMM + segment VLM refinement part (B. Adami): a ResNet-50 + causal MS-TCN phase model,
classical baselines (median, mode, HMM), and a frozen vision-language model (Qwen2.5-VL 3B, or 7B in 4-bit) that
reviews doubtful segments of the HMM-smoothed timeline. For each segment the VLM sees frames from the segment, one
labelled reference frame per candidate phase (from training videos), the surrounding timeline, the model's
confidences and the workflow rules; it must pick one of the candidate phases, and a validator checks the answer
before it is applied. No model is trained or fine-tuned for the refinement. Also included: paired bootstrap tests,
ablations and the explanation audit.

## Repository layout

```
├── README.md                this file
├── requirements.txt         points to hmm_vlm_refinement/requirements.txt
└── hmm_vlm_refinement/      code, job scripts, result tables, per-run outputs  → hmm_vlm_refinement/README.md
```

## Main result (test videos 49–80, on top of HMM)

| Method | Acc | Edit | F1@25 |
|---|---|---|---|
| HMM | 90.8 | 68.1 | 78.6 |
| HMM + VLM (Qwen2.5-VL-7B, 4-bit) + 1 reference frame per phase | 91.0 | 79.5 | 87.2 |
| Difference (paired bootstrap over 32 test videos) | +0.17 [-1.13, +1.48], p = 0.80 | +11.4 [5.7, 16.8], p < 0.001 | +8.6 [5.2, 12.0], p < 0.001 |

Edit and F1@25 improve significantly (also after Bonferroni over 4 metrics); accuracy does not, and a mode filter
on the TCN remains the most accurate method (91.7). Settings (prompt v1, threshold 0.8, segments < 60 s, 1
reference frame per candidate phase) were fixed on validation videos 41–48 before the test run. Full tables:
`hmm_vlm_refinement/results/` (`main_vs_hmm.md`, `paired_bootstrap.md`, `ablations.md`, `val_improve.md`).

## How to run

```bash
pip install -r requirements.txt
cd hmm_vlm_refinement
bash tests/test_pipeline.sh                 # ~1 min smoke test on synthetic data, no dataset needed
python scripts/paired_bootstrap.py          # significance tests from results/per_video_vs_hmm.csv
```

Full pipeline (needs Cholec80 from CAMMA, https://camma.unistra.fr/datasets/, CC BY-NC-SA 4.0, not included;
path set in `hmm_vlm_refinement/jobs/env.sh`), as SLURM jobs or with `bash`:

| Job | What it does |
|---|---|
| `jobs/01_base.slurm` | 1-fps frames, ResNet-50, causal MS-TCN, baselines (median, mode, HMM) |
| `jobs/02_pilot.slurm`, `jobs/03_vlm.slurm` | VLM pilot, then all VLM runs, ablations and tables (`run_all.sh`) |
| `jobs/04_val_improve.sh`, `jobs/05_test_improve.sh` | 7B 4-bit and reference-frame variants on validation, then the test runs |

Split: videos 1–40 train, 41–48 validation, 49–80 test. Details: `hmm_vlm_refinement/README.md`.

This is a research prototype for offline video annotation, not a clinical system.

The whole-video LLM refiner and the segment VLM refiner (teammates' parts) are on branch `teammates`.
