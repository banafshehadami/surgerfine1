# Validation tuning (videos 41-48 only, VLM on top of HMM, Qwen2.5-VL-3B)

All deltas are vs. the HMM output the VLM starts from (`--ref runs/bl_tcn/hmm`). 21,437 val frames (1 fps).
Prompt v1 = original; v2 = conservative ('keep unless clearly different, if unsure keep') + describe-then-decide;
v3 = v2 + a change is allowed only to the model's top-2 phases that fit the neighbouring phases under the rules.
Helpful / harmful = applied changes (queries) whose segment majority GT is the new / the old label.

| Config | prompt | thr | min-len | acc | Edit | F1@25 | queries | helpful | harmful | changed frames | corr. prec % | regress % | net gain (frames) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HMM | - | - | - | 92.0 | 61.9 | 73.9 | 0 | - | - | 0 | - | - | 0 |
| v1_t05_m30 | v1 | 0.5 | 30 | 92.1 | 66.7 | 77.8 | 29 | 4 | 2 | 298 | 50.0 | 50.0 | 6 |
| v1_t07_m30 | v1 | 0.7 | 30 | 92.1 | 65.9 | 77.2 | 29 | 3 | 2 | 297 | 50.0 | 50.0 | 5 |
| v1_t08_m30 | v1 | 0.8 | 30 | 92.1 | 65.9 | 77.2 | 29 | 3 | 2 | 297 | 50.0 | 50.0 | 5 |
| v1_t09_m30 | v1 | 0.9 | 30 | 91.8 | 65.0 | 76.5 | 29 | 2 | 2 | 221 | 33.3 | 66.7 | -71 |
| v1_t05_m60 | v1 | 0.5 | 60 | 92.0 | 71.4 | 81.0 | 41 | 6 | 4 | 465 | 53.9 | 39.7 | 13 |
| v1_t07_m60 | v1 | 0.7 | 60 | 92.1 | 69.4 | 79.6 | 41 | 5 | 3 | 444 | 53.9 | 37.6 | 32 |
| **v1_t08_m60** (chosen) | v1 | 0.8 | 60 | 92.1 | 69.4 | 79.6 | 41 | 5 | 3 | 444 | 53.9 | 37.6 | 32 |
| v1_t09_m60 | v1 | 0.9 | 60 | 91.9 | 68.5 | 78.8 | 41 | 4 | 3 | 368 | 42.3 | 47.0 | -44 |
| v2_t05_m30 | v2 | 0.5 | 30 | 90.5 | 76.7 | 84.7 | 29 | 4 | 7 | 508 | 43.8 | 55.0 | -167 |
| v3_t05_m30 | v3 | 0.5 | 30 | 90.7 | 72.2 | 81.5 | 29 | 4 | 4 | 472 | 52.0 | 48.0 | -134 |
| v2_t08_m60 | v2 | 0.8 | 60 | 90.3 | 74.3 | 82.4 | 41 | 4 | 8 | 607 | 37.5 | 55.7 | -219 |
| v3_t08_m60 | v3 | 0.8 | 60 | 90.7 | 71.5 | 81.1 | 41 | 4 | 4 | 475 | 52.0 | 48.0 | -137 |

Reproduce: `bash jobs/02b_val_tuning.sh` then `BEST_T=0.8 BEST_M=60 bash jobs/02b_val_tuning.sh` (cached responses are reused).
