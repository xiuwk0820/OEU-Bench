# Release validation

The portable implementation was checked against the archived SCOPE reference implementation and the source installation.

- All 13 tests passed under PyTorch 2.6.0 on CPU. Tests cover tied-score frame metrics, causal score holding, event matching, unknown annotation coverage, calibration budgets, media matching, causal forecasts, startup validity and joint-training gradients.
- The exported reference checkpoint strictly loads with `weights_only=True`. On the parity fixture, logits, base logits, bounded corrections and forecast tensors agree exactly with the archived model (maximum absolute difference 0).
- Local data preparation resolved all 2,278 benchmark test videos on the source installation without matching errors. The fixed core contains 1,087 videos.
- A synthetic one-step training check completed, saved a checkpoint, reloaded it with `weights_only=True`, and delivered a causal inference stream with zero startup score. This is a software check, not an additional benchmark result.
- Seven JSONL metadata views are accompanied by SHA-256 checksums in `manifest.json`. Source videos and server paths are not included.

These checks validate the release interfaces and model export. See the individual scripts for the training, calibration and evaluation procedures.
