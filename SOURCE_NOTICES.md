# OEU-Bench source notices

The public index records split membership, source file identifiers and timing information. Some providers encode categories in filenames. The audit records OEU-Bench exclusions and duplicate decisions. The distribution omits video files, annotation files, per-event labels and time boundaries. The preparation tool reads annotations from the providers on your machine. Use the resulting files in accordance with the relevant source terms.

## Original sources

- **UCF-Crime** — Waqas Sultani, Chen Chen and Mubarak Shah. [Real-World Anomaly Detection in Surveillance Videos](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/), CVPR 2018. [Official test annotations](https://github.com/WaqasSultani/AnomalyDetectionCVPR2018/blob/master/Temporal_Anomaly_Annotation.txt). The local converter uses the source frame endpoints and clips five ends at verified video lengths.
- **XD-Violence** — Peng Wu, Jing Liu, Yujia Shi, Yujia Sun, Fangtao Shao, Zhaoyang Wu and Zhiwei Yang. [Not only Look, but also Listen](https://roc-ng.github.io/XD-Violence/), ECCV 2020. [Official test annotations](https://roc-ng.github.io/XD-Violence/images/annotations.txt). The local converter reads the provider's frame pairs and filename conventions.
- **CueBench** — Yating Yu et al. [CueBench](https://arxiv.org/abs/2511.00613), AAAI 2026. The [dataset card](https://huggingface.co/datasets/CueBench/CueBench/blob/main/README.md) lists [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) and specifies research and non-commercial use of processed video data. Original creators retain rights to their videos. The converter merges labeled spans and leaves all other time unknown.
- **ASHEN Dataset** — [dead4556, ASHEN Dataset](https://huggingface.co/datasets/dead4556/ASHEN-Dataset), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OEU-Bench selects a subset, excludes possible overlaps, assigns development membership and converts frame indices to seconds locally. Preserve attribution, the license link and modification notices for non-commercial reuse.

## License scope

The [MIT license for OEU-Bench software](https://github.com/xiuwk0820/OEU-Bench/blob/main/LICENSE) covers the original implementation. SCOPE checkpoints have a [separate model license](https://huggingface.co/xiuwk/SCOPE/blob/main/LICENSE). Neither license grants rights to third-party media, source annotations or frames reproduced in paper illustrations. We found no explicit general redistribution grant for UCF-Crime or XD-Violence annotations in the cited provider materials. Obtain those files from their providers.

Please cite OEU-Bench and the sources you use. For questions about source permissions, consult the respective providers. For index corrections or removal requests, [open an issue](https://github.com/xiuwk0820/OEU-Bench/issues) with the relevant record IDs.
