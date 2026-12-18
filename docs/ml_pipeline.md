# ML pipeline

How footage becomes training data, how each model is trained and judged, how it is released, and how coach corrections flow back. Written for the fixed, elevated, full-court camera profile; broadcast footage is out of scope until v1.

The pipeline is **modular**: one model per job, each with its own dataset version, metrics and release gate. There is no single end-to-end "pickleball brain".

---

## 1. The loop

```mermaid
flowchart LR
  subgraph Data["Data (versioned)"]
    A[Capture<br/>fixed elevated camera<br/>+ consent] --> B[Ingest<br/>hash · probe · rights check]
    B --> C[Quality gate<br/>full court? static? fps?]
    C --> D[Sample frames / clips]
    D --> E[Annotate in CVAT<br/>handbook · double-label gold]
    E --> F[Build dataset version<br/>manifest + labels + split-by-match]
  end
  subgraph Train["Train & judge (per component)"]
    F --> G[Train / tune<br/>config + seed + data version]
    G --> H[Evaluate on val<br/>per-class · slices · calibration]
    H -->|iterate| G
    H --> I{Release gate<br/>on frozen gold set}
  end
  subgraph Ship["Release & run"]
    I -->|pass| J[Register<br/>MLflow + model card]
    J --> K[Batch inference<br/>per match, idempotent]
    K --> L[Dashboard<br/>findings with evidence]
  end
  L --> M[Coach corrections<br/>original kept]
  M --> N[Review queue<br/>adjudicate]
  N -->|next dataset version| F
  I -->|fail| G
```

Corrections never retrain a production model directly. They enter a reviewed queue and only become training data in the **next** dataset version.

## 2. Stages

| # | Stage | Input → output | Tool | Rule |
|---|---|---|---|---|
| 0 | Capture | Match → video file + consent record | Camera on 3–4 m mast | Full court in frame, camera never moves, ≥ 50 fps preferred |
| 1 | Ingest | Video → manifest entry (sha256, fps, size, duration, rights) | `pbml manifest` + ffprobe | Original is immutable; items without authorised rights are refused |
| 2 | Quality gate | Manifest entry → `quality: ok / limited / unsuitable` | Rules first (cuts, motion, court visibility) | Unsuitable footage never enters training or evaluation |
| 3 | Sampling | Video → frame / clip lists | `pbml frames` + ffmpeg | Sparse for court geometry, uniform for players, dense windows around contacts |
| 4 | Annotation | Frames / clips → labels | CVAT | Written handbook; ~10% double-labelled; disagreements adjudicated by a coach |
| 5 | Dataset build | Labels + manifest → `ds-<component>-vN` | `pbml split` + DVC | Split by **whole match** (and source recording); gold set frozen and never tuned on |
| 6 | Train / tune | Dataset version + config → checkpoint | `pbml train` (PyTorch; laptop, Colab or RunPod) | Every run logs data version, code commit, config, seed |
| 7 | Evaluate | Checkpoint → metric report | `pbml evaluate` + MLflow | Per-class, confidence calibration; thresholds tuned on val only. Per-slice reports (venue, lighting, distance) are not built yet |
| 8 | Gate + register | Report on gold → pass / fail → registry | `pbml evaluate --split gold --gate` + MLflow registry | Thresholds live in `ml/configs/*.yaml`; a model card is required |
| 9 | Batch inference | Match video → events, tracks, rallies | Celery GPU worker | Idempotent; processing manifest records every model / config / input hash |
| 10 | Feedback | Corrections → review queue → labels | Dashboard → CVAT | Prioritise by uncertainty and impact; feedback stored apart from ground truth |

## 3. Components

Built in this order — each one depends on the quality of the one before.

| Component | Output | Baseline (start here) | Custom training likely? | Primary metrics | First gate (provisional) |
|---|---|---|---|---|---|
| **Court calibration** | Image ↔ court homography | Manual 4–12 point clicks; then a keypoint model pretrained on tennis courts | Medium | Reprojection error (px), position error (cm) | ≤ 8 px mean reprojection on gold |
| **Player detection** | Boxes per frame | Pretrained COCO person detector (RT-DETR / MMDetection) | Likely fine-tune | Precision, recall, mAP@0.5 | Recall ≥ 0.95 on visible players |
| **Player tracking** | 4 identities across the match | ByteTrack / BoT-SORT, tuned not trained | Tuning | IDF1, ID switches per rally | ≤ 1 critical ID switch per 10 rallies |
| **Ball tracking** | Ball candidates + trajectory | TrackNet-style heatmap model, pretrained on PadelTracker100 | High | Recall on visible-ball frames, localisation error | Recall ≥ 0.80 at fixed false-positive rate |
| **Rally segmentation** | Rally start / end times | Rules on tracks + ball (serve pose, ball dead) | Likely | Boundary F1 at ±1.0 s, mean timestamp error | Boundary F1 ≥ 0.90 |
| **Contact / shot spotting** | Contact timestamps + hitter | Ball direction change + nearest player | Likely | Event F1 at ±0.2 s, hitter accuracy | Event F1 ≥ 0.80 |
| **Shot classification** | Class + confidence, or *unknown* | Short-clip model with an abstain threshold | Likely | Macro-F1, per-class recall, unknown rate, ECE | Macro-F1 ≥ 0.70 on reported classes; unknown ≤ 15% |

Gates are **starting points to argue about**, not promises. Real thresholds are set once a baseline and a gold set exist (requirements doc §9.2). A class that misses its gate is either hidden from reports or labelled by hand.

## 4. Data rules

- **Rights before anything.** Each manifest item carries `rights.status`, `permitted_uses` (`train`, `eval`, `report`), a consent reference and the date checked. The tools refuse to put non-authorised items into any split.
- **Split by match, never by frame.** Frames from one match, or one source recording, always land in the same split. Assignment is a stable hash of the match id, so adding matches never reshuffles old ones.
- **Gold set.** A fixed list of matches in `ml/datasets/gold.txt`, double-annotated and adjudicated. Never used to train, tune thresholds or pick checkpoints. Only read by the release gate.
- **Hold-outs for robustness.** Keep at least one venue (and, when possible, one lighting condition) entirely out of training to measure generalisation.
- **Manifests in git, media in object storage.** `ml/datasets/` holds JSONL manifests and split files; video and frames live in S3 (Mumbai region), tracked with DVC.
- **Unknown is a label.** Annotators can mark *cannot determine from this angle*; models are trained and scored with it.

## 5. Versioning and naming

| Thing | Format | Example |
|---|---|---|
| Dataset | `ds-<component>-v<N>` | `ds-shots-v3` |
| Model | `<component>-<major>.<minor>.<patch>` | `shot-classifier-0.3.1` |
| Schema | `shared/schemas` `SCHEMA_VERSION` | `0.1.0` |
| Processing run | `run-<match>-<config-hash>` | `run-denver-2026-10-18-a91f` |

A report can always be traced to the exact dataset, model, schema and config versions behind it.

## 6. Where things run

| Work | Where |
|---|---|
| Manifests, splits, metrics, tests | Laptop (stdlib + pydantic) |
| Pretrained baselines on short clips | Laptop GPU (RTX 3050, 4 GB) — inference only, small batches |
| Fine-tuning detectors, ball model, shot model | Colab Pro → RunPod / Lambda on demand |
| Processing uploaded matches | One on-demand GPU worker (Modal / RunPod Serverless) |
| Experiment tracking + registry | MLflow (self-hosted) |

## 7. Release 0 — the first run through this pipeline

1. Record 1–2 authorised matches; fill in consent and rights.
2. `pbml manifest` → `pbml frames --plan uniform` → annotate ~300 frames of players and 12 court points per match in CVAT.
3. Run the pretrained detector + ByteTrack; measure recall and ID switches with `pbml.metrics`.
4. Calibrate the court by hand; measure reprojection error.
5. Tag 20–30 rallies by hand to test the schema and the rally-boundary metric.
6. Produce an annotated video and a top-down position plot.
7. Decide: **go**, **go with reduced scope**, or **pause** (requirements doc §16.3).

## 8. Code layout

```
shared/schemas/          pickleball_schemas — Match, Track, Rally, ShotEvent, Correction (pydantic) + JSON Schema export
ml/
  pbml/                  pipeline toolkit
    manifest.py          dataset items, rights checks, video probing
    splits.py            match-level splits, gold set, leakage checks
    frames.py            sampling plans → ffmpeg commands
    metrics.py           classification, event spotting, rally boundaries, calibration, detection AP, homography error
    gates.py             release-gate checks against ml/configs
    datasets.py          label formats per component; split-aware loading (gold only for the gate)
    court.py             the 12 court landmarks, homography fitting and projection
    imaging.py           image I/O, label-aware augmentation, heatmap targets / loss / decoding
    imbalance.py         class weights, focal loss, balanced sampling, probability calibration
    engine.py            the shared training loop (AMP, EMA, early stopping, resume)
    runlog.py            config loading, lineage, run records, MLflow logging
    features.py          per-frame match features: the input of the timeline models
    components/          one module per component, each with train() and evaluate()
    cli.py               python -m pbml <command>
  configs/               one YAML per component: baseline, data, metrics, gates, training settings
  datasets/              manifests, split files, gold.txt (no media)
  data/                  dataset versions: labels.jsonl + media (not in git)
  runs/                  training runs: checkpoints, reports, lineage (not in git)
  model_cards/           TEMPLATE.md + one card per released model
  tests/                 unit tests + synthetic-data training tests for every component
```

Install, label formats and the train / evaluate commands are in [`ml_training.md`](ml_training.md).

## 9. Licences to watch

- **Ultralytics YOLO is AGPL-3.0.** Fine for quick experiments; anything that ships needs Apache/MIT-licensed models (RT-DETR, MMDetection, MMPose) or a paid licence.
- Check each tracker, ball-model and dataset licence before use, and record it in [`data_sources.md`](data_sources.md).
