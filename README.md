<div align="center">

# OEU-Bench
### Understanding Online Video Anomaly Detection Through Event Response

[**Benchmark**](https://huggingface.co/datasets/xiuwk/OEU-Bench-v1) · [**SCOPE Weights**](https://huggingface.co/xiuwk/SCOPE) · [**Quick Start**](#quick-start) · [**Evaluation**](#evaluation) · [**Citation**](#citation)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](#run-scope)
[![Code license](https://img.shields.io/badge/Code-MIT-12786D)](LICENSE)

</div>

## Overview

Online monitoring depends on **when evidence becomes available**, **whether an event is covered**, and **whether a new alarm starts after onset**. OEU-Bench brings these questions into one evaluation framework, alongside frame-level AP and AUC.

The benchmark harmonizes **9,723 existing videos from four sources**, preserving event timelines, source identities, fixed splits, and known annotation coverage. Its causal interface lets heterogeneous models be evaluated on the same observation and score-delivery timeline.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Figure 1: OEU-Bench connects current anomaly evidence and predictive video modeling through a unified causal event-response protocol.">
</p>
<p align="center"><sub><b>OEU-Bench in one view.</b> Current observations, predictive context, and evidence availability connect frame discrimination with event response. The scale statistics describe the full release.</sub></p>

### What the benchmark brings together

- **🕒 Causal score delivery.** Each score records the observations it uses and the earliest time it can be delivered.
- **🚨 Event response.** Event coverage, strict new-alarm recall, delay, misses, and normal-video false alarms complement frame ranking.
- **🔭 Predictive evidence.** SCOPE interprets multi-horizon forecast comparisons using the current video state.

## SCOPE

**Semantic Comparison of Observed and Predicted Evidence** combines a current-state detector with a predictive comparison path. Frozen CLIP features describe the video; a shared causal Transformer forms forecasts at **1, 3, and 5 seconds**. When an observation arrives, the model compares it with the earlier forecasts and uses the current state to gate a bounded correction to the detector logit.

<p align="center">
  <img src="assets/scope.png" width="100%" alt="SCOPE architecture: frozen CLIP visual features, current-state understanding, multi-horizon causal forecasts, state-conditioned comparison, and residual score fusion.">
</p>
<p align="center"><sub><b>Current state explains predictive evidence.</b> The direct detector supplies an anomaly logit; state-conditioned forecast comparisons adjust it when their target observation becomes available.</sub></p>

<details>
<summary><b>Inside the model</b></summary>

- **Visual input:** unnormalized 512-dimensional OpenAI CLIP ViT-B/16 features at 1 Hz.
- **Understanding:** four causal TCN blocks with a gated temporal readout.
- **Forecasting:** a shared four-layer causal Transformer, horizon embeddings, and residual feature forecasts over a 32-position history.
- **Comparison:** signed projection, cosine disagreement, log distance, and log-norm change retain complementary evidence at each horizon.
- **Fusion:** a state gate conditions the comparison; its correction is bounded to (−2, 2) and added to the detector logit before sigmoid.
- **Startup:** short histories repeat the earliest observed feature; horizons contribute only when valid history exists.

Implementation: [`scope/model.py`](scope/model.py) · [`scope/encoder.py`](scope/encoder.py) · [Configuration](configs/scope.json)

</details>

## Benchmark

The full release combines **UCF-Crime, XD-Violence, CueBench, and ASHEN** into **6,693 training**, **752 development**, and **2,278 test** records. Its fully annotated UCF-Crime/XD-Violence core contains **1,087 test videos and 1,390 events**. CueBench and ASHEN retain their source-specific annotation coverage.

**[Browse the metadata →](https://huggingface.co/datasets/xiuwk/OEU-Bench-v1)** &nbsp; · &nbsp; **[Read the schema →](https://huggingface.co/datasets/xiuwk/OEU-Bench-v1/blob/main/SCHEMA.md)**

The public JSONL index fixes split membership, video identity and frame timing. The [local builder](tools/build_metadata.py) converts annotations from the original providers into seven verified views. You can evaluate existing scores without downloading video. To run a model, obtain the videos from their providers.

<details>
<summary><b>Local evaluation views and checksums</b></summary>

```text
train.jsonl                  6,693 training records
validation.jsonl               752 development records
test.jsonl                   2,278 test records
├── test_core.jsonl          1,087 UCF-Crime / XD-Violence records
├── test_cuebench.jsonl      1,143 partially annotated records
└── test_ashen.jsonl            48 fully covered abnormal records
calibration_normal.jsonl       296 normal development records
manifest.json                File hashes and record counts
```

The three source-specific test files are subsets of `test.jsonl`. Time intervals use seconds and the half-open convention `[start, end)`. Unknown annotation regions are excluded from frame metrics.

**Original sources:** [UCF-Crime](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) · [XD-Violence](https://roc-ng.github.io/XD-Violence/) · [CueBench](https://huggingface.co/datasets/CueBench/CueBench) · [ASHEN](https://huggingface.co/datasets/dead4556/ASHEN-Dataset)

</details>

## Quick start

Use **Python 3.10+**. SCOPE feature extraction uses a Linux environment with Decord support.

```bash
git clone https://github.com/xiuwk0820/OEU-Bench.git
cd OEU-Bench
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

hf download xiuwk/OEU-Bench-v1 --repo-type dataset --local-dir data/index
python tools/build_metadata.py --download
```

Review the [source terms](SOURCE_NOTICES.md) before downloading. The builder fetches five small annotation files from the providers, checks their SHA-256 digests and writes the seven views to `data/oeu`. For offline use, put the five files in `data/upstream` under the [names in SOURCES](tools/build_metadata.py) and omit `--download`. The three index files and exclusion audit remain in `data/index`.

If you already have scores, continue to [evaluation](#evaluation). For feature extraction, match the core metadata to your downloaded videos:

```bash
python tools/prepare_data.py \
  --metadata-dir data/oeu \
  --view test_core \
  --ucf-root /path/to/UCF-Crime \
  --xd-root /path/to/XD-Violence \
  --output outputs/test_core_local.jsonl
```

The tool checks file identities and sizes and writes a local manifest. For decoder-level frame-count and fps checks, install `requirements-media.txt` and add `--check-media`.

## Run SCOPE

Install the model dependencies and download the released reference and initialization checkpoints:

```bash
pip install -r requirements-scope.txt
hf download xiuwk/SCOPE --local-dir checkpoints/scope
```

Extract frozen CLIP features, then generate causal score streams:

```bash
python -m scope.extract \
  --manifest outputs/test_core_local.jsonl \
  --output-dir features

python -m scope.infer \
  --manifest data/oeu/test_core.jsonl \
  --features features \
  --checkpoint checkpoints/scope/scope.pt \
  --output outputs/test_scores.jsonl
```

**[Download checkpoints →](https://huggingface.co/xiuwk/SCOPE)** &nbsp; · &nbsp; **[Model card →](https://huggingface.co/xiuwk/SCOPE/blob/main/README.md)** &nbsp; · &nbsp; **[Checksums →](https://huggingface.co/xiuwk/SCOPE/blob/main/weights_manifest.json)**

<details>
<summary><b>Feature extraction and checkpoint details</b></summary>

- `scope.pt` contains the reference jointly trained model, exported without optimizer state.
- `scope_initial.pt` is the initialization used for the released joint-training recipe.
- Checkpoints strictly load with `torch.load(..., weights_only=True)`.
- Frozen CLIP backbone weights are obtained separately through the upstream OpenAI CLIP implementation.
- At each integer decision time `t`, extraction reads frame `floor(t * fps) - 1` and records its completed-observation time. It stores one hashed NPZ per video.
- The feature loader also supports 50-token feature arrays by taking token zero.

</details>

<details>
<summary><b>Joint training: prepare data, extract features, and train</b></summary>

Prepare the core video bags and CueBench interval-supervised records:

```bash
python tools/prepare_data.py \
  --metadata-dir data/oeu --view train \
  --datasets ucf_crime xd_violence CueBench \
  --ucf-root /path/to/UCF-Crime --xd-root /path/to/XD-Violence \
  --cue-root /path/to/CueBench \
  --output outputs/train_local.jsonl

python tools/prepare_data.py \
  --metadata-dir data/oeu --view validation \
  --datasets ucf_crime xd_violence CueBench \
  --ucf-root /path/to/UCF-Crime --xd-root /path/to/XD-Violence \
  --cue-root /path/to/CueBench \
  --output outputs/validation_local.jsonl

python -m scope.extract --manifest outputs/train_local.jsonl --output-dir features
python -m scope.extract --manifest outputs/validation_local.jsonl --output-dir features

python -m scope.train \
  --metadata-dir data/oeu --features features \
  --initial-checkpoint checkpoints/scope/scope_initial.pt \
  --config configs/scope.json \
  --output-dir outputs/scope
```

The recipe jointly optimizes the detector, predictor, state gate, and comparison head with video MIL, prediction regression, hard-normal ranking, and known-interval temporal BCE. Checkpoints are selected using known-frame AP on CueBench development videos.

Resume with `--resume outputs/scope/last.pt`; use `--max-steps` to limit a software check. See [`scope/train.py`](scope/train.py) for the training loop and [`configs/scope.json`](configs/scope.json) for its settings.

</details>

## Evaluation

### 1. Deliver a causal score stream

Each JSONL record identifies the video, decision time, latest observed time, and score:

```json
{"video_id":"your-video-id","decision_time":3.0,"observed_until":3.0,"score":0.72}
```

Use video IDs from the benchmark metadata. Scores lie in `[0, 1]`, remain active until the next delivery, and are zero before the first valid output.

### 2. Calibrate on normal development videos

Generate a development score stream covering the **296 normal calibration videos**, then select the threshold under the development alarm budget. For SCOPE, run the same preparation and extraction steps with `--view calibration_normal` and a separate local manifest. Run inference with `--manifest data/oeu/calibration_normal.jsonl --output outputs/development_scores.jsonl`.

```bash
python tools/calibrate.py \
  --manifest data/oeu/calibration_normal.jsonl \
  --predictions outputs/development_scores.jsonl \
  --max-fa-per-hour 1.662 \
  --max-alarm-time-fraction 0.01 \
  --output outputs/calibration.json
```

### 3. Evaluate with the fixed threshold

```bash
python tools/evaluate.py \
  --ground-truth data/oeu/test_core.jsonl \
  --predictions outputs/test_scores.jsonl \
  --calibration outputs/calibration.json \
  --output outputs/metrics.json
```

The evaluator reports **frame AP / AUC**, **event coverage**, **strict new-alarm recall**, **miss rate**, **post-onset matched-alarm delay**, and **normal-video FA/h**, both pooled and by source. Alarm matching is one-to-one; unknown annotation time is excluded from frame metrics.

<details>
<summary><b>Coverage and strict recall measure different responses</b></summary>

**Coverage R@1/3/5** credits an alarm overlapping the early part of an event, including alarms already active at onset. **Strict R@1/3/5** requires a new alarm start at or after onset. Delay separately matches new alarm starts within events and summarizes matched events. False alarms/hour counts alarm intervals on fully normal videos.

Thresholds are calibrated on development videos and applied unchanged to test. The test false-alarm rate is measured from those fixed decisions.

</details>

<details>
<summary><b>Repository guide and implementation checks</b></summary>

```text
OEU-Bench/
├── assets/                Paper illustrations
├── configs/scope.json     SCOPE training configuration
├── scope/
│   ├── model.py           Forecasting and state-conditioned comparison
│   ├── encoder.py         Causal detector and temporal readout
│   ├── extract.py         Frozen CLIP feature extraction
│   ├── train.py           Joint training
│   └── infer.py           Timestamped online score streams
├── tools/
│   ├── build_metadata.py  Rebuild and verify the seven local views
│   ├── prepare_data.py    Match source videos to benchmark identities
│   ├── calibrate.py       Development alarm-budget calibration
│   └── evaluate.py        Frame and event-response evaluation
├── tests/                 Protocol and model checks
└── CITATION.cff
```

```bash
python -m unittest discover -s tests -v
```

Checks cover causal forecasts, startup validity, joint gradients, tied-score metrics, event matching, annotation coverage, calibration, and data matching. Model export and release-interface checks are documented in [RELEASE_VALIDATION.md](RELEASE_VALIDATION.md).

</details>

## Citation

If you use OEU-Bench or SCOPE, please cite:

```bibtex
@misc{xiu2026oeubench,
  title   = {OEU-Bench: Understanding Online Video Anomaly Detection Through Event Response},
  author  = {Waikit Xiu and Qiang Lu},
  year    = {2026},
  url     = {https://github.com/xiuwk0820/OEU-Bench}
}
```

## Acknowledgments and license

SCOPE builds on [PyTorch](https://pytorch.org/) and frozen [OpenAI CLIP](https://github.com/openai/CLIP). OEU-Bench retains attribution to its four source datasets.

Original code uses the [MIT license](LICENSE). Source media and source-derived annotations retain their source-specific terms; see [SOURCE_NOTICES.md](SOURCE_NOTICES.md) and [THIRD_PARTY.md](THIRD_PARTY.md).

<div align="center">

**Observe the state. Interpret the forecast. Evaluate the response.**

[Benchmark](https://huggingface.co/datasets/xiuwk/OEU-Bench-v1) · [SCOPE weights](https://huggingface.co/xiuwk/SCOPE) · [Report an issue](https://github.com/xiuwk0820/OEU-Bench/issues)

</div>
