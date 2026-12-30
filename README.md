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

We are preparing the benchmark manifests, data preparation tools, evaluation interface, and SCOPE implementation for release.

## Data access

Source videos are obtained through their original dataset providers. The OEU-Bench preparation tools will match local source data to the fixed benchmark records and validate temporal metadata.

| Source | Official access |
|---|---|
| UCF-Crime | [Project page](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) |
| XD-Violence | [Project page](https://roc-ng.github.io/XD-Violence/) |
| CueBench | [Dataset](https://huggingface.co/datasets/CueBench/CueBench) |
| ASHEN | [Dataset](https://huggingface.co/datasets/dead4556/ASHEN-Dataset) |

Source data and annotations retain their respective attribution and usage terms. See [source notices](SOURCE_NOTICES.md).
