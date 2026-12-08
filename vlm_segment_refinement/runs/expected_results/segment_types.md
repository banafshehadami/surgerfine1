## Where changes help or hurt (test, number of queried segments)

| Set | Run | Segment type | fixed | broke | wrong→wrong | kept correct | kept wrong |
|---|---|---|---|---|---|---|---|
| TCN test | VLM text-only (v2) | island (A-x-A) | 84 | 8 | 4 | 75 | 47 |
| TCN test | VLM text-only (v2) | boundary (A-x-B) | 78 | 45 | 11 | 174 | 209 |
| TCN test | VLM text-only (v2) | video edge | 16 | 19 | 4 | 56 | 36 |
| TCN test | VLM text + frames (v2) | island (A-x-A) | 80 | 8 | 2 | 75 | 53 |
| TCN test | VLM text + frames (v2) | boundary (A-x-B) | 71 | 50 | 12 | 169 | 215 |
| TCN test | VLM text + frames (v2) | video edge | 21 | 33 | 1 | 42 | 34 |
| SurgicalMamba test | VLM text-only (v2) | island (A-x-A) | 8 | 2 | 0 | 14 | 29 |
| SurgicalMamba test | VLM text-only (v2) | boundary (A-x-B) | 18 | 39 | 4 | 77 | 114 |
| SurgicalMamba test | VLM text-only (v2) | video edge | 15 | 2 | 1 | 65 | 24 |
| SurgicalMamba test | VLM text + frames (v2) | island (A-x-A) | 24 | 3 | 2 | 13 | 11 |
| SurgicalMamba test | VLM text + frames (v2) | boundary (A-x-B) | 38 | 55 | 14 | 61 | 84 |
| SurgicalMamba test | VLM text + frames (v2) | video edge | 13 | 28 | 3 | 39 | 24 |
