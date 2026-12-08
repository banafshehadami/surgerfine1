# Segment-level VLM relabeling of surgical phase predictions (Cholec80)

Code for one part of the CAP 6414 team project *Training-Free Multimodal Reasoning for Joint Refinement of
Surgical Phase and Instrument Predictions* (Qingyang Liu, Shajedul Hasan Arman, Banafsheh Adami,
University of Central Florida). This part covers proposal weeks 3–7: the VLM prompts, the deterministic
validator, and the comparisons and ablations of the segment-level VLM refiner.

A frozen phase model (TCN or SurgicalMamba) labels every second of a video. This code finds the short,
suspicious segments in that timeline, asks a vision-language model (Qwen2.5-VL-7B) which phase each segment
shows, and lets a rule-based validator decide whether the answer may change the prediction. Nothing is
trained.

```
frozen predictions (1 label per second)        video frames (1 fps)
          │                                            │
          ▼                                            │
 build_packets.py   pick every predicted segment shorter than 60 s
          │         evidence packet = 2 frames before + 4 inside + 2 after, predicted phase,
          │         candidate phases, confidence, recent timeline, phase-order rules, tool probabilities
          ▼
 query_vlm.py       Qwen2.5-VL (or mock / oracle / rules backend) → JSON {evidence, phase, confidence}
          │         every reply is cached in runs/<run>/responses.jsonl (re-running resumes)
          ▼
 apply_decisions.py validator: valid JSON? phase is a candidate? legal phase order? confidence ≥ 0.8?
          │         pass → relabel the whole segment;  fail → keep the original label
          ▼
 refined predictions (.npz) → make_tables.py (accuracy, Jaccard, precision, recall, Edit, F1@50)
```

---

## Folder contents

```
vlm_segment_refinement/
├── README.md
├── requirements.txt
├── Modelfile                     Ollama model definition (qwen2.5vl:7b with an 8,192-token context)
├── refine/                       the method
│   ├── evidence.py               segment selection and evidence packets
│   ├── knowledge.py              phase descriptions, tool cues, durations (from training videos 1–40 only)
│   ├── prompts.py                prompt versions v1 and v2, input switches for ablations
│   ├── backends.py               hf (transformers), openai (Ollama / vLLM server), mock, oracle, rules
│   ├── validator.py              JSON parsing and the four validator checks
│   ├── apply.py                  applies accepted relabels to the predictions
│   ├── baselines.py              median / mode filters, HMM Viterbi and causal filtering
│   ├── evaluation.py             in-memory scoring, correction precision and regression rate
│   └── paths.py                  folder layout (override data location with VLM_REFINE_DATA)
├── surgrefine/                   Cholec80 constants, label reader, metrics (team's week 1–2 code, unchanged)
├── scripts/
│   ├── download_cholec80.py      fetch single videos / annotation files from the official ZIP (resumable)
│   ├── make_labels.py            raw annotations → data/labels/videoXX.csv (1 row per second)
│   ├── extract_frames.py         video → data/frames/videoXX/000000.jpg (1 fps, 448×252, resumable)
│   ├── build_packets.py          step 1: evidence packets
│   ├── show_prompt.py            print the exact prompt for one packet (optionally save its frames)
│   ├── smoke_test_vlm.py         check that the VLM answers
│   ├── query_vlm.py              step 2: ask the VLM (cached, resumable)
│   ├── apply_decisions.py        step 3: validator + refined predictions + scores
│   ├── sweep_tau.py              confidence threshold sweep (validation only)
│   ├── run_baselines.py          temporal smoothing baselines
│   └── make_tables.py            every result table from the cached replies
├── slurm/query_vlm.sbatch        template for a GPU cluster (--backend hf)
├── data/
│   ├── predictions/tcn/          frozen TCN predictions, videos 41–80 (team, weeks 1–2)
│   ├── predictions/surgicalmamba/ frozen SurgicalMamba predictions, videos 49–80 (team)
│   ├── team_reference/           team's verified Viterbi / GPT scores (reference rows in the main table)
│   ├── cholec80/                 empty: raw downloads go here
│   ├── labels/                   empty: created by make_labels.py
│   └── frames/                   empty: created by extract_frames.py
└── runs/
    ├── packets/                  evidence packets used for all reported results (tcn_val, tcn_test, mamba_test)
    ├── <run>/responses.jsonl     cached model replies for all 22 runs, with args.json (exact settings)
    └── expected_results/         the tables make_tables.py should reproduce
```

Prediction files (`videoXX.npz`) hold `phase_probs` [T, 7] and `phase_pred` [T] at 1 fps (TCN files also hold
tool probabilities). Label files are `sec, phase, Grasper, Bipolar, Hook, Scissors, Clipper, Irrigator, SpecimenBag`.

Not included (on purpose): Cholec80 videos, frames and labels (dataset license, size), refined prediction
folders (re-created in seconds), any keys or passwords. No API key is needed: the VLM runs locally.

---

## 1. Install

Python 3.10 or newer (tested on 3.10 / Linux and 3.14 / macOS). Run every command from this folder.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`ffmpeg` is needed only for frame extraction (macOS: `brew install ffmpeg`; Ubuntu: `sudo apt install ffmpeg`).

---

## 2. Quick check: reproduce all result tables (no GPU, no videos, ~5 minutes)

The cached model replies are included, so the tables need only the ground-truth labels of videos 41–80.

```bash
python scripts/download_cholec80.py --ids 41-80 --annotations-only --workers 16   # small text files
python scripts/make_labels.py --ids 41-80                                         # → data/labels/
python scripts/make_tables.py                                                     # → runs/results/
diff runs/results/main_test.md runs/expected_results/main_test.md && echo "main table reproduced"
```

If you already have the official dataset extracted, skip the download and run
`python scripts/make_labels.py --ids 41-80 --root /path/to/cholec80` instead.

`make_tables.py` writes four tables (Markdown and CSV): `main_test` (test videos 49–80, both backbones),
`val_ablation` (validation videos 41–48), `validator` (validator decisions per run) and `segment_types`
(where relabels help or hurt).

---

## 3. Full pipeline (re-running the model)

### 3.1 Videos and frames

```bash
python scripts/download_cholec80.py --ids 41-80 --annotations --list            # sizes only
python scripts/download_cholec80.py --ids 41-48 --annotations --workers 16       # validation videos
python scripts/download_cholec80.py --ids 49-80 --annotations --workers 16       # test videos
python scripts/make_labels.py --ids 41-80
python scripts/extract_frames.py --ids 41-80                                     # → data/frames/
```

The official server allows about 0.1 MB/s per connection, so use 8–16 workers. Both scripts resume where they
stopped if you run the same command again (Ctrl+C is safe). Each download is checked against the ZIP's CRC32;
frame counts are checked against the label files. Frame k is second k of the video, the same indexing as the
labels and predictions. Only videos 41–80 are needed: the phase models are already trained.

### 3.2 Start the VLM

**Mac or any machine without an NVIDIA GPU (what we used): Ollama**

```bash
ollama serve                                    # in a separate terminal (skip if the Ollama app is running)
ollama pull qwen2.5vl:7b                        # ~6 GB, 4-bit (Q4_K_M)
ollama create qwen2.5vl-8k -f Modelfile         # 8,192-token context so prompt + 8 images always fit
python scripts/smoke_test_vlm.py --backend openai --base-url http://localhost:11434/v1 \
    --model qwen2.5vl-8k --image data/frames/video41/000600.jpg
```

All VLM commands below use `--backend openai --base-url http://localhost:11434/v1 --model qwen2.5vl-8k`.
Set them once:

```bash
VLM="--backend openai --base-url http://localhost:11434/v1 --model qwen2.5vl-8k"
```

**NVIDIA GPU (≥ 24 GB for the 7B model in bf16)**: `pip install torch transformers accelerate packaging`, then use
`VLM="--backend hf --model Qwen/Qwen2.5-VL-7B-Instruct"` (the first run downloads ~16 GB). On a cluster, adapt
`slurm/query_vlm.sbatch`. Note that bf16 weights can give slightly different answers than the 4-bit Ollama model.

### 3.3 Evidence packets

The packets used for the reported results are in `runs/packets/`. To rebuild them:

```bash
python scripts/build_packets.py --split val  --out runs/packets/tcn_val.jsonl                 # 166 segments
python scripts/build_packets.py --split test --out runs/packets/tcn_test.jsonl                # 866 segments
python scripts/build_packets.py --pred data/predictions/surgicalmamba --split test \
    --out runs/packets/mamba_test.jsonl                                                       # 412 segments
python scripts/show_prompt.py --packets runs/packets/tcn_val.jsonl --idx 0                    # read one prompt
```

Rebuilt packets are identical to the included ones, except that each frame gets an `"exists": true` flag once
the frames are present. Ground truth is never written into a packet.

### 3.4 Reference runs without a VLM (seconds)

```bash
for b in mock oracle rules; do
  python scripts/query_vlm.py --packets runs/packets/tcn_val.jsonl --out runs/tcn_val_$b --backend $b
done
python scripts/apply_decisions.py --packets runs/packets/tcn_val.jsonl --responses runs/tcn_val_mock
python scripts/apply_decisions.py --packets runs/packets/tcn_val.jsonl --responses runs/tcn_val_oracle --tau 0
python scripts/run_baselines.py --split val --out runs/baselines/tcn_val
```

`mock` always keeps the label and must reproduce the raw scores exactly (TCN validation: accuracy 91.6,
Jaccard 77.6). `oracle` answers with the true majority phase of each segment: an upper bound for this segment
selection, not a method (validation: 95.4 / 88.5). `rules` merges isolated islands and uses tool cues.

### 3.5 Validation runs (videos 41–48): choose the prompt and threshold

Each run reuses the same packets with different inputs and writes its own folder.
`--inputs full` = `image,preds,conf,timeline,rules,tools`.

| Run folder | Command flags | Purpose |
|---|---|---|
| `tcn_val_text` | `--prompt v1 --inputs preds,conf,timeline,rules,tools` | prompt v1, no frames |
| `tcn_val_full` | `--prompt v1 --inputs full --tool-actions` | prompt v1, frames |
| `tcn_val_text_v2` | `--prompt v2 --inputs preds,conf,timeline,rules,tools` | prompt v2, no frames |
| `tcn_val_full_v2` | `--prompt v2 --inputs full` | prompt v2, frames |
| `tcn_val_imgonly_v2` | `--prompt v2 --inputs image` | frames only, no predictions |
| `tcn_val_text_v2_noconf` | `--prompt v2 --inputs preds,timeline,rules,tools` | − confidence |
| `tcn_val_text_v2_notimeline` | `--prompt v2 --inputs preds,conf,rules,tools` | − timeline |
| `tcn_val_text_v2_norules` | `--prompt v2 --inputs preds,conf,timeline,tools` | − phase-order rules |
| `tcn_val_text_v2_notools` | `--prompt v2 --inputs preds,conf,timeline,rules` | − tool probabilities |

Example:

```bash
python scripts/query_vlm.py --packets runs/packets/tcn_val.jsonl --out runs/tcn_val_full_v2 $VLM \
    --prompt v2 --inputs full
python scripts/sweep_tau.py --packets runs/packets/tcn_val.jsonl --responses runs/tcn_val_full_v2
python scripts/apply_decisions.py --packets runs/packets/tcn_val.jsonl --responses runs/tcn_val_full_v2 \
    --tau 0.8                     # add --no-order-check for the validator ablation
```

Settings frozen on validation and used for test: **prompt v2, τ = 0.8, phase-order check on, segments < 60 s**.

### 3.6 Test runs (videos 49–80), run once with the frozen settings

```bash
for b in tcn mamba; do
  P=runs/packets/${b}_test.jsonl
  python scripts/query_vlm.py --packets $P --out runs/${b}_test_text_v2 $VLM --prompt v2 \
      --inputs preds,conf,timeline,rules,tools
  python scripts/query_vlm.py --packets $P --out runs/${b}_test_full_v2 $VLM --prompt v2 --inputs full
  for r in mock oracle rules; do
    python scripts/query_vlm.py --packets $P --out runs/${b}_test_$r --backend $r
  done
  python scripts/apply_decisions.py --packets $P --responses runs/${b}_test_full_v2 --tau 0.8
done
python scripts/make_tables.py
```

`apply_decisions.py` writes `runs/<run>/pred_tau0.8/videoXX.npz` (same format as the input predictions) and
`queries.jsonl` (validator status, new phase, confidence and the model's evidence sentence for every segment).
Validator status codes: `keep`, `applied`, `invalid_json`, `bad_phase` (answer not a candidate),
`illegal_transition`, `low_conf`, `missing`. Only `applied` changes a prediction.

---

## 4. Expected results

Test videos 49–80, prompt v2, τ = 0.8 (full tables: `runs/expected_results/`). Accuracy / Jaccard / precision /
recall are per phase, per video, then averaged over videos; F1@50 is the segmental F1 at 50% overlap. All
boundaries are strict.

| Backbone | Method | Accuracy | Jaccard | Precision | Recall | F1@50 |
|---|---|---|---|---|---|---|
| SurgicalMamba | Raw predictions | 94.50 | 81.24 | 88.33 | 89.91 | 53.33 |
| | Rules, same segments | 94.75 | 82.31 | 89.55 | 90.03 | 59.30 |
| | VLM text only | 94.16 | 81.28 | 90.24 | 89.13 | 63.69 |
| | VLM text + frames | 93.07 | 75.36 | 88.80 | 83.10 | 69.70 |
| | Oracle, same segments (upper bound) | 95.80 | 86.51 | 93.17 | 91.92 | 89.50 |
| TCN | Raw predictions | 91.16 | 76.96 | 85.64 | 88.60 | 39.59 |
| | Rules, same segments | 91.58 | 78.41 | 87.12 | 88.30 | 48.69 |
| | VLM text only | 90.62 | 75.23 | 85.78 | 84.88 | 55.35 |
| | VLM text + frames | 90.10 | 71.06 | 83.73 | 81.67 | 52.86 |
| | Oracle, same segments (upper bound) | 93.58 | 85.77 | 92.31 | 92.35 | 82.18 |

Validator on the text + frames runs: TCN 278 applied, 370 kept, 23 low confidence, 140 illegal phase order,
55 not a candidate; SurgicalMamba 180 / 178 / 12 / 22 / 20. None of the 2,556 test replies failed to parse.

Run time on an Apple M2 Pro (Ollama, 4-bit 7B): about 2.6–2.8 s per text-only query and 9.3–10.1 s per query
with 8 frames, i.e. about 40 min (text) and 2.4 h (frames) for the 866 TCN test segments.

---

## 5. Reproducibility notes

- Prompt wording, τ and the 60 s segment length were chosen on validation videos 41–48 only; test videos were run
  once per configuration. The TCN checkpoint was also selected on 41–48, so validation scores are optimistic.
  SurgicalMamba has no validation predictions, so its settings come from the TCN validation runs.
- Prior knowledge in the prompt (phase order, tool cues, durations) comes from training videos 1–40 only.
- Decoding is greedy (temperature 0); `--seed 0` and a hash of each prompt are saved with every run.
- The 4-bit Ollama model can answer slightly differently on other hardware or Ollama versions. The cached replies in
  `runs/` reproduce the reported tables exactly; re-running the model should give close but not identical numbers.
- Correction precision and regression rate in `apply_decisions.py` / `make_tables.py` are pooled over all changed
  seconds.

---

## 6. Credits and citations

- **Dataset:** Cholec80 — A. P. Twinanda et al., "EndoNet: A Deep Architecture for Recognition Tasks on
  Laparoscopic Videos," IEEE TMI, 2017. Distributed by CAMMA under CC BY-NC-SA 4.0 (non-commercial use only).
  Frames were processed locally and never sent to an external service.
- **VLM:** Qwen2.5-VL — S. Bai et al., "Qwen2.5-VL Technical Report," 2025
  (https://github.com/QwenLM/Qwen2.5-VL), run through Ollama (https://ollama.com) or Hugging Face transformers.
- **Frozen phase models (team, weeks 1–2):** multi-stage causal TCN after TeCNO (T. Czempiel et al., MICCAI 2020)
  and MS-TCN (Y. A. Farha and J. Gall, CVPR 2019); SurgicalMamba predictions from the released Surgical-Mamba
  checkpoint (https://github.com/sukjuoh/Surgical-Mamba).
- **`surgrefine/`** and the Viterbi / GPT reference scores in `data/team_reference/`: team code and experiments
  (Q. Liu, B. Adami).
- **Downloader:** uses `remotezip` (https://github.com/gtsystem/python-remotezip) for byte-range access to the ZIP.
- **This part** (segment selection, evidence packets, prompts, backends, validator, baselines, evaluation and
  table scripts): Shajedul Hasan Arman.
