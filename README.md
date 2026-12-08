# Can Language Models Improve Surgical Phase Prediction? Training-Free LLM and VLM Refinement on Cholec80

CAP 6614 team project. Banafsheh Adami, Qingyang Liu, Shajedul Hasan Arman, University of Central Florida.

## 1. What this project does

A phase model watches a gallbladder removal surgery (laparoscopic cholecystectomy) and labels every second of the
video with one of seven surgical phases. It makes mistakes, often short wrong pieces in the middle of a longer
phase. We test whether language models can fix these mistakes **without any training**: the phase model stays
frozen, and the language model only reads its output.

We compare three ways to do this:

- **Whole-video LLM refiner.** We send one prompt per video with the predicted timeline (phase IDs and durations).
  A large language model (LLM) returns a corrected timeline. We tested 19 LLMs, open and hosted. We also tried two
  richer prompts: labels + confidence scores, and labels + confidence + tool and anatomy cues (from YOLO and DeepLabV3).
- **Segment VLM refiner.** A vision-language model (VLM), Qwen2.5-VL-7B, looks only at predicted segments shorter
  than 60 s, with and without video frames. A rule-based validator then decides whether to apply each new label.
- **HMM + segment VLM refiner with reference frames.** We first smooth the TCN timeline with an HMM (a simple
  statistical model of how phases follow each other). Qwen2.5-VL (3B, or 7B in 4-bit) then reviews doubtful
  segments. It sees frames from the segment and one labelled example frame ("reference frame") per candidate phase.

We compare all three with simple references: the raw predictions, Viterbi decoding (the most likely phase sequence
under fixed phase-to-phase transition rules), rules, and an upper bound that uses the true labels. All methods are
scored on the same 32 held-out test videos (49–80), 76,757 one-second samples per backbone. A backbone is the phase
model that makes the first predictions; we use two, SurgicalMamba and a TCN.

## 2. Main results

All numbers are in % on test videos 49–80. Terms used below:

- **Accuracy:** share of seconds with the correct phase.
- **Jaccard, precision, recall:** computed per phase within each video, then averaged over videos. We use strict
  boundaries (no ±10 s tolerance).
- **F1@50 / F1@25:** segment-level F1 at 50% / 25% overlap. They show how clean the timeline is.
- **Edit score:** how close the order of predicted segments is to the true order. Higher means fewer broken pieces.

**Table 1. Whole-video LLM and segment VLM** (Accuracy / Jaccard / precision / recall, and F1@50):

| Method | SurgicalMamba | F1@50 | TCN | F1@50 |
|---|---|---|---|---|
| Raw predictions | 94.50 / 81.24 / 88.33 / 89.91 | 53.33 | 91.16 / 76.96 / 85.64 / 88.60 | 39.59 |
| Viterbi decoding | 95.04 / 83.84 / 91.90 / 90.75 | 90.93 | 91.77 / 80.97 / 89.64 / 90.13 | 84.37 |
| Whole-video LLM, best (Gemini 3.1 Pro Preview, labels only) | 95.43 / 84.21 / 91.17 / 90.92 | 92.34 | 93.24 / 79.94 / 87.62 / 89.74 | 85.66 |
| Segment VLM, text only (Qwen2.5-VL-7B) | 94.16 / 81.28 / 90.24 / 89.13 | 63.69 | 90.62 / 75.23 / 85.78 / 84.88 | 55.35 |
| Segment VLM, text + frames | 93.07 / 75.36 / 88.80 / 83.10 | 69.70 | 90.10 / 71.06 / 83.73 / 81.67 | 52.86 |
| Segment relabel with true labels (upper bound, not a method) | 95.80 / 86.51 / 93.17 / 91.92 | 89.50 | 93.58 / 85.77 / 92.31 / 92.35 | 82.18 |

**Table 2. HMM + segment VLM with reference frames** (TCN backbone, `hmm_vlm_refinement/`). The difference row
comes from a paired bootstrap over the 32 test videos: we resample the videos many times to get a 95% confidence
interval (in brackets) and a p-value.

| Method | Acc | Edit | F1@25 |
|---|---|---|---|
| HMM | 90.8 | 68.1 | 78.6 |
| HMM + VLM (Qwen2.5-VL-7B, 4-bit) + 1 reference frame per phase | 91.0 | 79.5 | 87.2 |
| Difference (paired bootstrap over 32 test videos) | +0.17 [-1.13, +1.48], p = 0.80 | +11.4 [5.7, 16.8], p < 0.001 | +8.6 [5.2, 12.0], p < 0.001 |

What we learned:

- The best text-only LLM (Gemini) beats both raw backbones and comes close to Viterbi. It has higher Jaccard on
  SurgicalMamba and lower Jaccard on TCN. Most of the 19 LLMs do not beat the raw predictions.
- Giving raw frames to a local 7B VLM lowered the per-second scores. The gap to the upper bound shows that the
  problem is the model's judgement, not which segments it reviews.
- With labelled reference frames on top of the HMM, the timeline gets much cleaner: Edit and F1@25 improve
  significantly. Accuracy does not change significantly, and a mode filter on the TCN is still the most accurate
  method (91.7).

Full tables:

- `Cholec80_Labels_Only/Cholec80_Labels_Only_Results.csv` (all 19 LLMs, usable-reply counts)
- `Cholec80_Labels_Only/Cholec80_Viterbi_Only_Results.csv`
- `Cholec80_Confidence_And_Cues/Cholec80_Confidence_And_Cues_Results.csv` (confidence and cue prompts: 76 LLM rows + 2 raw)
- `vlm_segment_refinement/runs/expected_results/` (VLM main table, validation ablations, validator decisions,
  help/hurt analysis)
- `hmm_vlm_refinement/results/` (TCN baselines, HMM + VLM refinement, paired bootstrap, ablations)

## 3. Repository layout and who made what

```
surgerfine1-main/
├── README.md                     this file
├── requirements.txt              CPU environment for all offline reproduction steps
├── hmm_vlm_refinement/           ResNet-50 + causal MS-TCN training, baselines (median, mode, HMM), HMM + VLM
│                                 refinement with reference frames, bootstrap, ablations, audit → hmm_vlm_refinement/README.md
├── Cholec80_Labels_Only/         whole-video LLM refiner (19 LLMs) and Viterbi  → Cholec80_Labels_Only/README.md
├── Cholec80_Confidence_And_Cues/ whole-video LLM refiner with confidence and tool/anatomy cues
│                                 → Cholec80_Confidence_And_Cues/README.md
└── vlm_segment_refinement/       segment VLM refiner with validator             → vlm_segment_refinement/README.md
```

SurgicalMamba inference code: to be added by S. H. Arman.

**Branches:** `main` = all parts; `banafsheh` = HMM + VLM refinement (B. Adami); `teammates` = whole-video LLM
refiner and segment VLM refiner; `add-confidence-and-cues` = confidence and cue prompts (Q. Liu).

| Part | Created by | Uses (not modified, not redistributed) |
|---|---|---|
| ResNet-50 + causal MS-TCN backbone, baselines (median, mode, HMM), metrics (`hmm_vlm_refinement/`) | B. Adami (with Q. Liu, weeks 1–2). Own reimplementation in the style of TeCNO / MS-TCN; no code copied | PyTorch, torchvision ResNet-50 ImageNet weights |
| SurgicalMamba backbone | S. H. Arman (inference code: to be added) | SurgicalMamba source (pinned commit) and released checkpoint, downloaded at run time; `mamba_ssm` wheel |
| Whole-video LLM refiner (19 LLMs) and Viterbi (`Cholec80_Labels_Only/`) | Team: prompts, runners, parser, verifier, Viterbi decoder and saved replies | Open LLM weights from Hugging Face (pinned revisions in `model_revisions.tsv`), hosted APIs, Janus source for the Janus models |
| Whole-video LLM with confidence and tool/anatomy cues (`Cholec80_Confidence_And_Cues/`) | Q. Liu: confidence and cue prompts, YOLO tool and DeepLabV3 anatomy cues, runs on both backbones, verifier | Same LLMs as above; YOLOv8 and DeepLabV3 checkpoints downloaded at run time |
| Segment VLM refiner (`vlm_segment_refinement/`) | Method and validator design: B. Adami; implementation, Ollama runs with/without frames, validator statistics, oracle analysis: S. H. Arman | Qwen2.5-VL-7B through Ollama or Hugging Face transformers |
| HMM + VLM refinement with reference frames, bootstrap, ablations, audit (`hmm_vlm_refinement/`) | B. Adami | Qwen2.5-VL-3B / 7B-Instruct through Hugging Face transformers, bitsandbytes 4-bit |

## 4. Quick start: reproduce the main results (CPU only, a few minutes)

You need only a CPU and Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then run the checks:

```bash
cd Cholec80_Labels_Only
python verify_labels_only.py --write-csv reproduced.csv            # 40 rows: 19 LLMs × 2 backbones + raw
python verify_viterbi_only.py --write-csv reproduced_viterbi.csv   # Viterbi rows
cd ../Cholec80_Confidence_And_Cues
python verify_confidence_and_cues.py --write-csv reproduced.csv    # 78 rows: confidence and cue prompts
cd ../vlm_segment_refinement                                       # needs data/labels (section 5)
python scripts/make_tables.py                                      # → runs/results/*.md, *.csv
diff runs/results/main_test.md runs/expected_results/main_test.md
```

You should see:

- `PASS: 40 rows; 1216 raw replies checked, 897 usable; all metrics match at six decimals`
- `PASS: 64 decoded timelines match the originals exactly; both metric rows match at six decimals`
- no difference for `main_test.md`.

These scripts never call a model. They rebuild the prompts, check the prompt hashes against the saved replies,
apply the parsers and the validator again, and score the result against the labels.

## 5. Running the full pipeline

Each part's README has the details. Here is the short version.

**Extra environments.** You only need these to run the models again:

| To re-run | Environment |
|---|---|
| TCN training / inference, HMM + VLM refinement | `pip install -r hmm_vlm_refinement/requirements.txt` (PyTorch, one GPU; 16 GB is enough for the 7B model in 4-bit) |
| SurgicalMamba inference | Not available yet (see section 3) |
| Open LLMs (whole-video) | Linux, Python 3.11, CUDA 12.6, `Cholec80_Labels_Only/requirements-gpu.txt`, 48–80 GB GPU |
| Hosted LLMs | your own `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` (never stored in this repository) |
| Segment VLM | Ollama with `qwen2.5vl:7b` (any Mac or PC), or an NVIDIA GPU with ≥ 24 GB |

Any step that reads video also needs `ffmpeg`.

**Data.** The repository includes the frozen phase predictions of both backbones (every refiner starts from
these), the ground-truth phase labels for test videos 49–80 in `Cholec80_Labels_Only/inputs/ground_truth/`, and all
saved LLM/VLM replies, prompts and settings. That is enough to rescore every result.

Cholec80 has 80 videos, 7 phases and 7 tools. You can request it from CAMMA: https://camma.unistra.fr/datasets/.
We use the same split everywhere: train 1–40, validation 41–48, test 49–80, at 1 frame per second.

```bash
cd vlm_segment_refinement
# labels for videos 41–80 only (small text files, no videos):
python scripts/download_cholec80.py --ids 41-80 --annotations-only --workers 16
python scripts/make_labels.py --ids 41-80                     # → data/labels/videoXX.csv
# videos and 1 fps frames, only needed to re-run models (tens of GB; check sizes with --list):
python scripts/download_cholec80.py --ids 41-80 --annotations --workers 16
python scripts/extract_frames.py --ids 41-80                  # → data/frames/videoXX/000000.jpg (448×252)
```

The downloader fetches single files from the official ZIP. It resumes after an interruption and checks every
file's CRC. TCN training needs the full dataset (`hmm_vlm_refinement/scripts/prepare_cholec80.py`).

**Training.** We trained only the TCN. SurgicalMamba uses the authors' released checkpoint, and the refiners need
no training.

```bash
cd hmm_vlm_refinement
python scripts/prepare_cholec80.py --root /path/to/cholec80 --out data --size 250 --workers 8
python scripts/train_framenet.py --data data --out runs/base --epochs 4 --batch 64    # ResNet-50, ~1–2 h on 1 GPU
python scripts/train_tcn.py --base runs/base --data data --epochs 100                  # causal MS-TCN, minutes
```

We pick checkpoints on validation videos 41–48. We do not share the trained checkpoints, but the repository
includes the exact predictions they produced. The full pipeline is in `hmm_vlm_refinement/README.md`
(`jobs/01_base.slurm`).

**Inference.**

```bash
# Phase models → per-second predictions (.npz)
python hmm_vlm_refinement/scripts/train_tcn.py ...             # writes runs/base/pred_tcn/ (see above)

# HMM + VLM refinement with reference frames: see hmm_vlm_refinement/README.md (jobs/04_val_improve.sh, jobs/05_test_improve.sh)

# Whole-video LLM refiner: one model, one backbone (preview without --execute)
cd Cholec80_Labels_Only
python download_weights.py --model qwen3-vl-4b --execute
python rerun_labels_only.py --model qwen3-vl-4b --backbone mamba --checkpoint <snapshot path> --out fresh/q4b-mamba --execute
python rerun_labels_only.py --model gemini --backbone tcn --out fresh/gemini-tcn --execute     # needs GEMINI_API_KEY

# Segment VLM refiner (Ollama), frozen settings
cd vlm_segment_refinement
ollama pull qwen2.5vl:7b && ollama create qwen2.5vl-8k -f Modelfile
VLM="--backend openai --base-url http://localhost:11434/v1 --model qwen2.5vl-8k"
python scripts/query_vlm.py --packets runs/packets/tcn_test.jsonl --out runs/tcn_test_full_v2 $VLM --prompt v2 --inputs full
python scripts/apply_decisions.py --packets runs/packets/tcn_test.jsonl --responses runs/tcn_test_full_v2 --tau 0.8
```

New replies from LLMs and VLMs can differ from the saved ones, for example after provider updates or on other
hardware or quantization.

## 6. Settings

| Component | Final settings |
|---|---|
| TCN (`hmm_vlm_refinement/`) | ResNet-50 (ImageNet-1K V2): 4 epochs, batch 64, lr 1e-4. Causal MS-TCN: 2×10 layers, 64 ch, 100 epochs, lr 5e-4. Best validation checkpoint; no fixed seed in the original run |
| SurgicalMamba | Released `cholec80_release.pt`, upstream commit `f7708e7f…`, 1 fps, 224×224; no training |
| Viterbi | Transitions from the ground truth of videos 1–40 (pseudocount 0.5); transition weight 4.0 chosen on videos 41–48. See `Cholec80_Labels_Only/viterbi_only/frozen_config.json` |
| Whole-video LLMs | Labels-only prompt (`exact_prompts/`); open models: greedy decoding, JSON-grammar-constrained output (xgrammar), Qwen3.5 thinking off, pinned revisions (`model_revisions.tsv`); hosted models: provider defaults, low reasoning effort for Claude and Gemini, JSON-schema output where offered (`whole_timeline_raw_panel/provider.py`). Invalid replies keep the raw labels. See `Cholec80_Labels_Only/README.md` |
| HMM + VLM with reference frames | Qwen2.5-VL-7B-Instruct, bitsandbytes 4-bit; 1 labelled reference frame per candidate phase (training videos, seed 0); prompt v1; threshold 0.8; segments < 60 s. Settings fixed on validation videos 41–48 before the test run. See `hmm_vlm_refinement/README.md` |
| Segment VLM | Qwen2.5-VL-7B-Instruct, 4-bit Q4_K_M via Ollama, context 8,192; segments < 60 s; prompt v2; validator τ = 0.8 with phase-order check; greedy decoding, seed 0. Settings frozen on validation videos 41–48 before one test run. See `vlm_segment_refinement/runs/expected_results/settings.json` |

## 7. Data and licenses

Cholec80 is licensed CC BY-NC-SA 4.0 (non-commercial use only). This repository contains no videos, frames, model
weights or keys. Model weights follow their model cards (Llama 3.2 requires accepting Meta's license on Hugging
Face), and because the SurgicalMamba repository has no license file, we fetch its code from GitHub instead of
copying it here.

## 8. Citations

- Cholec80: A. P. Twinanda et al., "EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos,"
  IEEE TMI, 2017. https://camma.unistra.fr/datasets/
- SurgicalMamba: S. Oh and S. Sun, "SurgicalMamba: Dual-Path SSD with State Regramming for Online Surgical Phase
  Recognition," arXiv:2605.14889, 2026. https://github.com/sukjuoh/Surgical-Mamba
- TeCNO: T. Czempiel et al., "TeCNO: Surgical Phase Recognition with Multi-Stage Temporal Convolutional Networks,"
  MICCAI, 2020. MS-TCN: Y. A. Farha and J. Gall, CVPR, 2019. ResNet: K. He et al., CVPR, 2016.
- Qwen2.5-VL: S. Bai et al., "Qwen2.5-VL Technical Report," 2025. https://github.com/QwenLM/Qwen2.5-VL
- Open LLMs: exact Hugging Face repositories and revisions in `Cholec80_Labels_Only/model_revisions.tsv`;
  Janus: https://github.com/deepseek-ai/Janus. Tools: Hugging Face transformers, xgrammar, Ollama, remotezip.

This is a research prototype for offline video annotation, not a clinical system.
