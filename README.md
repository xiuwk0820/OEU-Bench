# OEU-Bench

**Understanding Online Video Anomaly Detection Through Event Response**

OEU-Bench harmonizes **9,723 videos from four sources** into a common framework for online anomaly-event evaluation. It connects source-derived event timelines, annotation coverage, and causal score-delivery timing to measure frame discrimination, event coverage, new-alarm response, delay, misses, and false alarms.

The benchmark includes unified temporal records, fixed data splits, coverage masks, source-to-benchmark mappings, and reproducible evaluation rules. **SCOPE** combines current-state evidence with state-conditioned multi-horizon forecast comparisons for online anomaly detection.

## Authors

Waikit Xiu — The University of Hong Kong  
Qiang Lu — Sun Yat-sen University (corresponding author)

## Resources

[Dataset repository on Hugging Face](https://huggingface.co/datasets/xiuwk/OEU-Bench)

## Release preparation

The private release now includes the metadata package, local data preparation tools, an exact alarm-budget calibrator, and a causal score-stream evaluator. The SCOPE model and training-code package is being organized separately.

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

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
hf download xiuwk/OEU-Bench oeu-bench-metadata-v1.zip --repo-type dataset --local-dir downloads
python -m zipfile -e downloads/oeu-bench-metadata-v1.zip downloads/oeu-bench
python tools/prepare_data.py --metadata-dir downloads/oeu-bench/metadata --view test_core --ucf-root /path/to/UCF-Crime --xd-root /path/to/XD-Violence --output outputs/test_core_local.jsonl
```

During private review, `hf download` requires access to this repository. Download source videos through the source links above. The preparation tool supports the original extraction layout or a unique filename match and checks file sizes. Add `--check-media` after installing `requirements-media.txt` to verify frame counts and fps. Matching does not copy or re-encode videos.

For other views, select `train`, `validation`, `test`, `test_cuebench`, `test_ashen`, or `calibration_normal`, supplying the corresponding source roots.

## Score-stream evaluation

Each JSONL prediction record contains `video_id`, `decision_time`, `observed_until`, and `score`. Times are in seconds; scores lie in [0, 1]. Scores are held until the next delivery, with zero before the first output.

```bash
python tools/calibrate.py --manifest downloads/oeu-bench/metadata/calibration_normal.jsonl --predictions development_scores.jsonl --max-fa-per-hour 1.662 --max-alarm-time-fraction 0.01 --output outputs/calibration.json
python tools/evaluate.py --ground-truth downloads/oeu-bench/metadata/test_core.jsonl --predictions test_scores.jsonl --calibration outputs/calibration.json --output outputs/metrics.json
```

The development prediction stream must cover the 296 videos in `calibration_normal.jsonl`. The evaluator reports pooled and per-source frame AP/AUC, event coverage, strict new-alarm recall, full-event misses, post-onset matched-alarm delay, and normal-video false alarms/hour. Unknown annotation time is excluded from frame metrics. Every alarm is matched to at most one event. Calibration uses development scores only.

## Validation

```bash
python -m unittest discover -s tests -v
```
