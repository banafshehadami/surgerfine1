# Validation: making the VLM use the images (videos 41-48 only, on top of HMM)

All runs: prompt v1, threshold 0.8, min_len 60, max 30 queries/video, reference = HMM (`--ref runs/bl_tcn/hmm`);
21,437 val frames. Same columns as `results/val_tuning.md`. Helpful / harmful = applied changes whose segment
majority GT is the new / the old label. Test videos were not used. Runs: `runs/val_improve/` (`jobs/04_val_improve.sh`).

| Config | prompt | thr | min-len | acc | Edit | F1@25 | queries | helpful | harmful | changed frames | corr. prec % | regress % | net gain (frames) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HMM | - | - | - | 92.0 | 61.9 | 73.9 | 0 | - | - | 0 | - | - | 0 |
| 3B v1 (chosen config, baseline) | v1 | 0.8 | 60 | 92.1 | 69.4 | 79.6 | 41 | 5 | 3 | 444 | 53.9 | 37.6 | 32 |
| 3B no-image | v1 | 0.8 | 60 | 92.0 | 64.0 | 75.6 | 41 | 1 | 2 | 103 | 50.0 | 50.0 | -7 |
| A: 7B 4-bit | v1 | 0.8 | 60 | 91.8 | 78.9 | 87.3 | 41 | 10 | 11 | 802 | 55.6 | 36.0 | -42 |
| A: 7B 4-bit no-image | v1 | 0.8 | 60 | 92.3 | 69.8 | 79.9 | 41 | 3 | 4 | 270 | 43.9 | 15.1 | 94 |
| B: 7B 4-bit + ref-frames 1 | v1 | 0.8 | 60 | 93.4 | 83.7 | 91.1 | 41 | 16 | 6 | 623 | 71.5 | 15.2 | 300 |
| B: 7B 4-bit + ref-frames 2 | v1 | 0.8 | 60 | 93.1 | 82.1 | 89.9 | 41 | 14 | 6 | 716 | 70.3 | 23.1 | 210 |
| C: 7B 4-bit + votes 3 | v1 | 0.8 | 60 | 91.7 | 78.2 | 86.8 | 41 | 9 | 11 | 749 | 55.6 | 37.5 | -73 |
| B: 3B + ref-frames 1 | v1 | 0.8 | 60 | 92.6 | 71.8 | 80.8 | 41 | 6 | 2 | 286 | 70.2 | 8.7 | 118 |
| B: 3B + ref-frames 2 | v1 | 0.8 | 60 | 92.6 | 73.3 | 81.9 | 41 | 7 | 2 | 295 | 69.5 | 8.7 | 125 |
| C: 3B + votes 3 | v1 | 0.8 | 60 | 92.2 | 67.4 | 78.3 | 41 | 4 | 2 | 367 | 56.6 | 32.7 | 43 |

**Image gap** (net gain with images minus net gain of the same model without images; > 0 means the images help)
and cost. s/call is measured on real VLM calls (cache misses); GPU peak = max allocated memory.

| Config | model / setting | applied | invalid | net gain | text-only net gain | image gap | regress % | VLM calls | s/call | GPU peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| 3B v1 (chosen config, baseline) | 3B bf16 | 9 | 0 | +32 | -7 | +39 | 37.6 | - | - | - |
| A: 7B 4-bit | 7B bnb-4bit | 24 | 0 | -42 | +94 | -136 | 36.0 | 41 | 1.99 | 6.33 |
| B: 7B 4-bit + ref-frames 1 | 7B bnb-4bit, refs 1 | 24 | 0 | +300 | +94 | +206 | 15.2 | 41 | 2.72 | 6.41 |
| B: 7B 4-bit + ref-frames 2 | 7B bnb-4bit, refs 2 | 23 | 0 | +210 | +94 | +116 | 23.1 | 41 | 3.0 | 6.5 |
| C: 7B 4-bit + votes 3 | 7B bnb-4bit, votes 3 | 23 | 0 | -73 | +94 | -167 | 37.5 | 79 | 2.01 | 6.33 |
| B: 3B + ref-frames 1 | 3B bf16, refs 1 | 11 | 0 | +118 | -7 | +125 | 8.7 | 41 | 2.43 | 7.77 |
| B: 3B + ref-frames 2 | 3B bf16, refs 2 | 12 | 0 | +125 | -7 | +132 | 8.7 | 41 | 2.7 | 7.85 |
| C: 3B + votes 3 | 3B bf16, votes 3 | 7 | 0 | +43 | -7 | +50 | 32.7 | 76 | 2.09 | 7.69 |
| 3B no-image | 3B bf16, text only, no image | 3 | 0 | -7 | - | - | 50.0 | 41 | 1.98 | 7.62 |
| A: 7B 4-bit no-image | 7B bnb-4bit, text only, no image | 11 | 0 | +94 | - | - | 15.1 | 41 | 1.79 | 6.22 |

**Decision rule:** a variant qualifies for test only if net gain > +32 AND regress % < 37.6 (the baseline row). Qualifying: B: 7B 4-bit + ref-frames 1, B: 7B 4-bit + ref-frames 2, B: 3B + ref-frames 1, B: 3B + ref-frames 2, C: 3B + votes 3.
