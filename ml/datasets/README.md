# Datasets

Manifests and split files only. Video and frames live in object storage (S3, Mumbai region) and are tracked with DVC.

| File | What |
|---|---|
| `manifest.jsonl` | One line per source video: hash, probe data, venue, quality, rights (`pbml manifest`) |
| `gold.txt` | Frozen gold matches — release gates only |
| `splits/<dataset-version>.json` | Item → train / val / test / gold / excluded (`pbml split`) |

Rules: split by whole match; items without authorised rights are excluded automatically; never edit a published split file — create a new dataset version.

The labelled data itself (`labels.jsonl` plus frames, clips or feature files) goes in `ml/data/<dataset-version>/`, which is not in git. The label format for each component is in [`docs/ml_training.md`](../../docs/ml_training.md#3-dataset-layout).
