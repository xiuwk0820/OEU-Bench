# OEU-Bench

**Understanding Online Video Anomaly Detection Through Event Response**

OEU-Bench harmonizes **9,723 videos from four sources** into a common framework for online anomaly-event evaluation. It connects source-derived event timelines, annotation coverage, and causal score-delivery timing to measure frame discrimination, event coverage, new-alarm response, delay, misses, and false alarms.

The benchmark includes unified temporal records, fixed data splits, coverage masks, source-to-benchmark mappings, and reproducible evaluation rules. **SCOPE** combines current-state evidence with state-conditioned multi-horizon forecast comparisons for online anomaly detection.

## Authors

Waikit Xiu — The University of Hong Kong  
Qiang Lu — Sun Yat-sen University (corresponding author)

## Resources

[Dataset repository on Hugging Face](https://huggingface.co/datasets/xiuwk/OEU-Bench)

## Release contents

The release includes the benchmark manifests, local data preparation tools, an exact alarm-budget calibrator, a causal score-stream evaluator, and the SCOPE model, training, feature-extraction, and inference code. [SCOPE checkpoints and initialization](https://huggingface.co/xiuwk/SCOPE) are available separately.

## Data access

Source videos are obtained through their original dataset providers. The OEU-Bench preparation tools will match local source data to the fixed benchmark records and validate temporal metadata.

| Source | Official access |
|---|---|
| UCF-Crime | [Project page](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) |
| XD-Violence | [Project page](https://roc-ng.github.io/XD-Violence/) |
| CueBench | [Dataset](https://huggingface.co/datasets/CueBench/CueBench) |
| ASHEN | [Dataset](https://huggingface.co/datasets/dead4556/ASHEN-Dataset) |

Source data and annotations retain their respective attribution and usage terms. See [source notices](SOURCE_NOTICES.md).

## Quick start

Requires Python 3.10 or later. SCOPE feature extraction uses a Linux environment with Decord support.

```bash
pip install -r requirements.txt
hf download xiuwk/OEU-Bench --repo-type dataset --local-dir data/oeu
python tools/prepare_data.py --metadata-dir data/oeu --view test_core --ucf-root /path/to/UCF-Crime --xd-root /path/to/XD-Violence --output outputs/test_core_local.jsonl
```

Download source videos through the source links above. The preparation tool supports the original extraction layout or a unique filename match and checks file sizes. Add `--check-media` after installing `requirements-media.txt` to verify frame counts and fps. Matching does not copy or re-encode videos.

For other views, select `train`, `validation`, `test`, `test_cuebench`, `test_ashen`, or `calibration_normal`, supplying the corresponding source roots.

## Score-stream evaluation

Each JSONL prediction record contains `video_id`, `decision_time`, `observed_until`, and `score`. Times are in seconds; scores lie in [0, 1]. Scores are held until the next delivery, with zero before the first output.

```bash
python tools/calibrate.py --manifest data/oeu/calibration_normal.jsonl --predictions development_scores.jsonl --max-fa-per-hour 1.662 --max-alarm-time-fraction 0.01 --output outputs/calibration.json
python tools/evaluate.py --ground-truth data/oeu/test_core.jsonl --predictions test_scores.jsonl --calibration outputs/calibration.json --output outputs/metrics.json
```

The development prediction stream must cover the 296 videos in `calibration_normal.jsonl`. The evaluator reports pooled and per-source frame AP/AUC, event coverage, strict new-alarm recall, full-event misses, post-onset matched-alarm delay, and normal-video false alarms/hour. Unknown annotation time is excluded from frame metrics. Every alarm is matched to at most one event. Calibration uses development scores only.

## Validation

```bash
python -m unittest discover -s tests -v
```

## SCOPE

The model uses frozen, unnormalized OpenAI CLIP ViT-B/16 features at 1 Hz. Its four causal TCN blocks provide the current-state representation; a shared four-layer causal Transformer produces horizon-conditioned forecasts. The state-conditioned comparison produces a correction bounded to (-2, 2). The CLIP encoder remains frozen during training.

Install the model dependencies and download the two checkpoints:

```bash
pip install -r requirements-scope.txt
hf download xiuwk/SCOPE --local-dir checkpoints/scope
```

### Extract features and run inference

```bash
python -m scope.extract --manifest outputs/test_core_local.jsonl --output-dir features
python -m scope.infer --manifest data/oeu/test_core.jsonl --features features --checkpoint checkpoints/scope/scope.pt --output outputs/test_scores.jsonl
```

The extractor reads frame `floor(t * fps) - 1` at each integer decision time `t`, and records its completed-observation time. It produces one hashed NPZ per video. The loader also accepts the original 50-token CLIP caches by taking token zero. Feature extraction uses the upstream OpenAI CLIP implementation and original pretrained checkpoint; SCOPE weights do not bundle the frozen CLIP backbone.

### Joint training

Prepare local train and development manifests with `tools/prepare_data.py --view train` and `--view validation`. For SCOPE, use `--datasets ucf_crime xd_violence CueBench` to omit unused ASHEN training data; supply the three source roots. Extract their frozen features into the same feature directory.

```bash
python -m scope.extract --manifest outputs/train_local.jsonl --output-dir features
python -m scope.extract --manifest outputs/validation_local.jsonl --output-dir features
python -m scope.train --metadata-dir data/oeu --features features --initial-checkpoint checkpoints/scope/scope_initial.pt --config configs/scope.json --output-dir outputs/scope
```

The released recipe starts from `scope_initial.pt`, the initialization used for the reference joint fit. It jointly optimizes the detector, predictor, state gate and comparison head using video MIL, prediction regression, hard-normal ranking, and known-interval temporal BCE. It selects checkpoints by known-frame AP on CueBench development videos. The full training configuration and individual loss definitions are included. To resume, pass `--resume outputs/scope/last.pt`. `--max-steps` limits steps for an implementation check.

After training, generate scores separately for `calibration_normal.jsonl` and `test_core.jsonl`, then use the calibration and evaluation commands above.

### Verification

The exported reference weights strictly load in the portable model and produce exactly the same CPU logits, forecasts, base logits and corrections as the archived model on the parity fixture. The test suite covers causal forecast masking, joint gradients, alarm matching, unknown annotation time, tied-score AP/AUC, calibration budgets and data matching. The preparation interface has matched all 2,278 benchmark test videos on the source installation. See [release validation](RELEASE_VALIDATION.md).
