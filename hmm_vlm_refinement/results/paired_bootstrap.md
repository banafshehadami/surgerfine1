# Paired bootstrap over the 32 test videos

Per-video differences A − B (from `results/per_video_vs_hmm.csv`), resampled over videos 20,000 times (seed 0).
Cell = mean difference [95% interval], two-sided bootstrap p, videos better/worse. `scripts/paired_bootstrap.py`.

| Comparison (A − B) | Acc (pts) | Edit (pts) | F1@25 (pts) | Net gain (frames/video) |
|---|---|---|---|---|
| primary vs HMM: 7B-4bit + 1 ref frame − HMM | +0.17 [-1.13, +1.48], p=0.801, 17/10 | +11.39 [+5.68, +16.82], p<0.001, 22/7 | +8.63 [+5.20, +11.99], p<0.001, 24/4 | +28.75 [-7.38, +83.41], p=0.193, 17/10 |
| primary vs old main: 7B-4bit + 1 ref frame − 3B VLM+HMM (old main) | +1.03 [+0.15, +2.00], p=0.019, 19/7 | +10.79 [+5.19, +16.07], p<0.001, 21/4 | +8.06 [+5.11, +11.01], p<0.001, 22/3 | +39.91 [+10.22, +82.72], p=0.001, 19/7 |
| image effect, 7B + refs: 7B-4bit + 1 ref frame − 7B-4bit TextOnly+HMM | +0.92 [-0.28, +2.33], p=0.143, 16/8 | +8.28 [+2.43, +13.83], p=0.005, 19/5 | +6.16 [+2.57, +9.79], p<0.001, 20/4 | +38.53 [+0.00, +89.91], p=0.050, 16/8 |
| secondary vs HMM: 3B + 2 ref frames − HMM | -0.29 [-1.31, +0.53], p=0.573, 11/10 | +2.93 [-1.16, +6.85], p=0.157, 15/7 | +2.32 [-0.24, +4.84], p=0.077, 14/8 | +8.78 [-7.19, +26.72], p=0.304, 11/10 |
| image effect, 3B + refs: 3B + 2 ref frames − 3B TextOnly+HMM | +0.22 [-0.48, +0.96], p=0.539, 11/7 | +4.00 [+0.88, +7.11], p=0.011, 14/4 | +2.91 [+1.15, +4.69], p=0.001, 13/6 | +14.81 [+1.44, +31.75], p=0.027, 11/7 |
| image effect, 3B old: 3B VLM+HMM (old main) − 3B TextOnly+HMM | -0.36 [-0.94, +0.10], p=0.165, 4/5 | +1.67 [-0.68, +4.03], p=0.166, 7/2 | +1.16 [-0.23, +2.64], p=0.108, 7/3 | -5.12 [-16.31, +2.78], p=0.298, 4/5 |
| old main vs HMM: 3B VLM+HMM (old main) − HMM | -0.86 [-1.84, -0.08], p=0.023, 6/10 | +0.60 [-2.65, +3.91], p=0.714, 10/7 | +0.57 [-1.44, +2.68], p=0.587, 9/8 | -11.16 [-30.03, +6.66], p=0.223, 6/10 |
| primary vs mode filter: 7B-4bit + 1 ref frame − Mode filter | -0.76 [-1.94, +0.37], p=0.196, 12/19 | +5.73 [-0.09, +11.62], p=0.054, 18/9 | +4.54 [+0.77, +8.53], p=0.018, 17/10 | +1.66 [-28.38, +41.22], p=0.993, 12/19 |

Bonferroni over the 4 metrics of the primary-vs-HMM comparison: significant if p < 0.05 / 4 = 0.0125.
Edit and F1@25 (p<0.001) pass; accuracy and net gain do not.

## Mode and Median filters on the HMM reference (for the headline table)

Metrics from `results/main_tcn.md` (unchanged); net gain re-expressed against the HMM: pooled over the
32 test videos = net gain vs raw TCN of the filter minus that of the HMM (frames).

| Method | Acc | Jacc | F1 | Edit | F1@25 | #seg | Net gain |
|---|---|---|---|---|---|---|---|
| Median | 91.6±6.6 | 79.0±9.3 | 85.9±7.5 | 72.2 | 81.7 | 10 | +779 |
| Mode | 91.7±6.6 | 80.0±9.3 | 86.9±7.3 | 73.8 | 82.7 | 10 | +867 |
