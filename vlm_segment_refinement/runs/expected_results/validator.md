## Validator decisions per run

| Set | Run | applied | keep | low_conf | illegal_transition | bad_phase | invalid_json | missing |
|---|---|---|---|---|---|---|---|---|
| TCN test | Rules, same segments | 147 | 653 | 66 | 0 | 0 | 0 | 0 |
| TCN test | VLM text-only (v2) | 269 | 451 | 56 | 83 | 7 | 0 | 0 |
| TCN test | VLM text + frames (v2) | 278 | 370 | 23 | 140 | 55 | 0 | 0 |
| TCN test | Oracle, same segments + validator | 351 | 391 | 0 | 124 | 0 | 0 | 0 |
| SurgicalMamba test | Rules, same segments | 38 | 363 | 11 | 0 | 0 | 0 | 0 |
| SurgicalMamba test | VLM text-only (v2) | 89 | 312 | 5 | 5 | 1 | 0 | 0 |
| SurgicalMamba test | VLM text + frames (v2) | 180 | 178 | 12 | 22 | 20 | 0 | 0 |
| SurgicalMamba test | Oracle, same segments + validator | 186 | 208 | 0 | 18 | 0 | 0 | 0 |
| TCN val | Prompt v1: Text-only | 49 | 7 | 107 | 3 | 0 | 0 | 0 |
| TCN val | Prompt v1: Text + frames | 88 | 22 | 40 | 15 | 1 | 0 | 0 |
| TCN val | Prompt v2: Text-only (all text inputs) | 71 | 87 | 7 | 0 | 1 | 0 | 0 |
| TCN val | Prompt v2: Text + frames | 64 | 67 | 3 | 7 | 25 | 0 | 0 |
| TCN val | Prompt v2: Frames only (image-only) | 36 | 31 | 0 | 99 | 0 | 0 | 0 |
