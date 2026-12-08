| Method | acc | prec | rec | jacc | f1 | edit | f1@10 | f1@25 | f1@50 | n_seg | tool_f1 | changed_frames | corr_prec | regress | net_gain | queries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HMM | 90.8±7.2 | 84.2 | 89.9 | 76.3±10.2 | 83.9±8.2 | 68.1 | 78.6 | 78.6 | 73.7 | 11 | 71.6 | 0 | - | - | 0 | 0 |
| VLM+HMM | 90.0±7.8 | 84.2 | 86.1 | 73.5±12.1 | 80.5±10.8 | 68.7 | 79.1 | 79.1 | 73.7 | 10 | 71.6 | 1191 | 35.8 | 58.3 | -357 | 147 |
| TextOnlyLLM+HMM | 90.3±7.6 | 83.8 | 86.9 | 73.9±12.2 | 81.1±10.7 | 67.1 | 78.0 | 78.0 | 73.5 | 10 | 71.6 | 775 | 36.7 | 63.3 | -193 | 147 |
| HMM-causal | 90.1±7.4 | 81.9 | 89.0 | 74.1±10.2 | 82.4±8.3 | 56.6 | 68.7 | 68.4 | 64.6 | 15 | 71.6 | 2198 | 30.7 | 60.0 | -608 | 0 |
| VLM-causal | 89.4±6.9 | 82.8 | 85.1 | 71.7±12.0 | 79.5±10.7 | 60.9 | 72.3 | 71.7 | 66.8 | 12 | 71.6 | 3343 | 31.6 | 57.6 | -796 | 276 |
| VLM3B+2ref+HMM | 90.5±7.2 | 85.7 | 85.4 | 74.1±13.7 | 80.7±12.3 | 71.1 | 80.9 | 80.9 | 74.9 | 9 | 71.6 | 1506 | 50.6 | 36.1 | 281 | 147 |
| TextOnly7B+HMM | 90.1±8.0 | 84.9 | 88.4 | 75.7±11.4 | 82.9±9.7 | 71.3 | 81.5 | 81.0 | 74.6 | 10 | 71.6 | 1377 | 49.0 | 34.0 | -313 | 147 |
| VLM7B+1ref+HMM | 91.0±6.2 | 86.8 | 85.9 | 75.5±11.7 | 81.8±10.4 | 79.5 | 87.2 | 87.2 | 80.6 | 8 | 71.6 | 2780 | 52.6 | 29.9 | 920 | 147 |

## Improvements (Nov 24): reference frames and a 4-bit 7B model, test, reference = HMM

Pre-registered before these test runs: `results/preregistration.md` (primary = 7B-4bit + 1 ref frame).
Settings as the main run (prompt v1, threshold 0.8, min_len 60, on HMM, max 60 queries/video). 7B = Qwen2.5-VL-7B-Instruct
in 4-bit bitsandbytes NF4; ref frames = labelled frames of each candidate phase from training videos 1-40.

| Method | Acc | Edit | F1@25 | Net gain | Corr. prec % | Regress % | Helpful / harmful / wrong→wrong | Videos +/− | Δacc [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| HMM | 90.8 | 68.1 | 78.6 | 0 | - | - | - | - | - |
| 3B VLM+HMM (old main) | 90.0 | 68.7 | 79.1 | -357 | 35.8 | 58.3 | 9 / 14 / 2 | 6/10 | -0.86 [-1.84, -0.08] |
| 3B TextOnly+HMM | 90.3 | 67.1 | 78.0 | -193 | 36.7 | 63.3 | 5 / 9 / 0 | 5/7 | -0.51 [-1.22, +0.07] |
| 3B + 2 ref frames (secondary) | 90.5 | 71.1 | 80.9 | +281 | 50.6 | 36.1 | 21 / 15 / 7 | 11/10 | -0.29 [-1.31, +0.53] |
| 7B-4bit TextOnly+HMM | 90.1 | 71.3 | 81.0 | -313 | 49.0 | 34.0 | 13 / 10 / 5 | 10/7 | -0.76 [-1.95, +0.14] |
| 7B-4bit + 1 ref frame (primary) | 91.0 | 79.5 | 87.2 | +920 | 52.6 | 29.9 | 43 / 17 / 13 | 17/10 | +0.17 [-1.13, +1.48] |

Image effect = net gain (VLM with images) − net gain (same model, text only), test:
- 3B, plain frames (old main): -357 − (-193) = **-164 frames**
- 3B + 2 ref frames: +281 − (-193) = **+474 frames**
- 7B-4bit + 1 ref frame: +920 − (-313) = **+1233 frames**
- model size alone (text only, 7B − 3B): -313 − (-193) = -120 frames
