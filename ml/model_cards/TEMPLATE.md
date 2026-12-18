# <model-name> <version>

| Field | |
|---|---|
| Released | YYYY-MM-DD |
| Component | court_calibration / player_detection / player_tracking / ball_tracking / rally_segmentation / contact_spotting / shot_classification |
| Intended use | What it does and the footage it supports (camera profile, fps, resolution) |
| Out of scope | What it must not be used to claim (e.g. fault calls, exact ball speed) |
| Training data | Dataset version, source types, rights status, split method |
| Labels | Taxonomy and annotation-handbook version |
| Evaluation | Gold-set results: headline metrics, per-class / per-slice table, calibration |
| Release gate | Config file + pass/fail output from `pbml gates` |
| Known limitations | Camera angles, occlusion, lighting, rare classes, failure examples |
| Human review | When outputs need review and how coaches correct them |
| Monitoring | Drift signals: unknown rate, confidence, correction rate, cost per match |
| Lineage | Code commit, config hash, MLflow run id |
| Approval | Reviewer, date, rollback version |
