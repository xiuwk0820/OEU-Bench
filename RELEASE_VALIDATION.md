# Release validation

The portable implementation was checked against the archived SCOPE reference implementation and the source installation.

- All 13 tests passed under PyTorch 2.6.0 on CPU. Tests cover tied-score frame metrics, causal score holding, event matching, unknown annotation coverage, calibration budgets, media matching, causal forecasts, startup validity and joint-training gradients.
- The exported reference checkpoint strictly loads with `weights_only=True`. On the parity fixture, logits, base logits, bounded corrections and forecast tensors agree exactly with the archived model (maximum absolute difference 0).
- Local data preparation resolved all 2,278 benchmark test videos on the source installation without matching errors. The fixed core contains 1,087 videos.
- A synthetic one-step training check completed, saved a checkpoint, reloaded it with `weights_only=True`, and delivered a causal inference stream with zero startup score. This is a software check, not an additional benchmark result.
- All 16 local tests passed with the three additional metadata conversion tests. The public version 1 index and five provider files reproduce the seven original JSONL views byte for byte. The core has 1,087 videos, 3,441,153 frames and 1,390 events. The full test view has 2,278 videos and 3,050 events. The builder verifies each file against a pinned SHA-256 digest before writing results.

These checks validate the release interfaces and model export. See the individual scripts for the training, calibration and evaluation procedures.
