# TAAC_day_week

This directory is a full TAAC-based runnable variant that adds two sequence-level
calendar features on top of the original baseline:

- `day-of-month` bucket embedding
- `day-of-week` bucket embedding

The original TAAC behavior is preserved, including:

- time-delta buckets (`time_bucket`)
- Beijing-local hour buckets (`hour_bucket`)
- NS token / query token / HyFormer block pipeline
- training and inference scripts with checkpoint saving / loading

What changed:

- `dataset.py`
  - emits `{domain}_day_bucket` and `{domain}_week_bucket`
  - day bucket range: `0..31` (`0` is padding, `1..31` are day-of-month)
  - week bucket range: `0..7` (`0` is padding, `1..7` are Monday..Sunday)
- `model.py`
  - `ModelInput` now carries `seq_day_buckets` and `seq_week_buckets`
  - sequence tokens add `day_embedding` and `week_embedding` on top of the existing time/hour embeddings
  - checkpoint-compatible model config now records `num_day_buckets` and `num_week_buckets`
- `train.py` / `infer.py`
  - wire the new bucket tensors end-to-end
  - persist the new bucket sizes into `train_config.json` so inference can rebuild the model
  - expose ablation switches: `--no_day_buckets` and `--no_week_buckets`

Notes:

- The day/week features are computed from Unix timestamps after applying UTC+8.
- Existing hour-level features are kept, so this is an additive change rather than a replacement.
- If you want an ablation, set the corresponding bucket count to `0` in the model config.
- Training examples:

  - disable day embedding only: `python train.py --no_day_buckets`
  - disable week embedding only: `python train.py --no_week_buckets`
  - disable both: `python train.py --no_day_buckets --no_week_buckets`
