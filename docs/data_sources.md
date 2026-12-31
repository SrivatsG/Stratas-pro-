# Data source register

Every dataset or footage source considered for the platform, with what it can be used for.
Checked 3 Nov 2026 unless noted. "Licence unverified" means the listing did not show terms — open the page and confirm before downloading.

**Bottom line (Nov 2026):** there is no public pickleball *match video* dataset with rally / shot annotations. Usable material falls into three groups:
1. coded tactical data (no video) for taxonomy, priors and metric validation;
2. small labelled-frame pickleball sets for bootstrapping detectors;
3. adjacent racket-sport datasets for pretraining ball tracking, court keypoints and shot spotting.

Training and — above all — the frozen gold evaluation set must come from **our own authorised fixed-camera footage**.

## Rights rule for this register
- A dataset licence (e.g. CC BY 4.0 on Roboflow) covers the *labels and the uploader's contribution*, not necessarily the underlying footage. Many community sets are frames from broadcast / YouTube video.
- Such sets are **prototype / research only** until the footage source is cleared. Never use them in the gold set, and keep them out of commercial model releases unless rights are confirmed.
- Record each source's split group so frames from the same match never cross train / test.

---

## A. Use now — pickleball, tabular / coded (no video)

| Source | Creator | Licence | Contents | Use for | Verdict |
|---|---|---|---|---|---|
| [Pickleball_MenDoubles_PPA2023 (figshare, via UVigo portal)](https://portalcientifico.uvigo.gal/documentos/69ef96fb4174ca34523f27ba) · article [doi:10.1177/17479541261436986](https://doi.org/10.1177/17479541261436986) | Univ. of Vigo (Vázquez-Estévez, Gutiérrez-Santiago; article Prieto-Lage et al.) | CC BY 4.0 | 2,344 points, 15 SF/F matches, 2023 PPA Tour men's doubles. SPSS .sav. Rally length, striking zone, finishing zone, final stroke type, point outcome | Shot taxonomy and zone definitions, rally-length bands, class priors, sanity-checking our metrics against expert coding | **Useful — download.** No video. Cite the authors |
| [Women's singles PPA dataset](https://doi.org/10.6084/m9.figshare.28124738.v1) | Prieto-Lage et al. (UVigo) | Check figshare record | Notational coding with the OI-PICKLEBALL-S23 category system; rally bands 1–4 / 5–8 / 9+ | Singles priors, category system reference | Useful for taxonomy; singles is secondary to doubles |
| [Men's singles notational analysis](https://portalcientifico.uvigo.gal/documentos/6727e9c67903a32777752be7) | UVigo | Article (Applied Sciences, 2024) | Game patterns, observational instrument | Coding-scheme reference | Read, don't train |
| [pklmart's Competitive Pickleball Extracts](https://www.kaggle.com/datasets/cakesofspan/pklmarts-competitive-pickleball-extracts) | pklmart (Kaggle) | Verify on Kaggle (subscription flag seen) | 300k+ shot / rally outcomes; tournament, match, game, rally, shot_type_ref, shot, player, team tables; doubles only | Schema design, metric definitions, Athlete Intelligence Graph prototyping, realistic dashboard data | **Useful for analytics, not CV** (logged earlier) |
| [Pickleball Match Data (Kaggle)](https://www.kaggle.com/datasets/nedzadcosic/pickleball-match-data) — checked 18 Dec 2026 | Nedzad Cosic + 1 (Kaggle) | CC BY 4.0 declared by the uploader, but the rows come from pickleballtournaments.com / pickleball.com, so check that site's terms before any commercial use | ~32,975 pro match *results* (PPA Tour + MLP, Feb 2021 – Mar 2026), one 12 MB CSV, 48 columns: round, completion time, winning team, event / draw, format (doubles 59%, singles 41%), player names, scores. No rallies, no shots, no video | Athlete side: prototype a rating (Elo-style) for the AIX "competitive performance" and "competition progression" dimensions; competition-result schema; game-score distributions as a sanity check on winners the app infers | **Not useful for training any video model** (nothing to learn ball, shots, rallies or players from). Modest use for the athlete-side rating once that work starts; pro-tour only, so no Indian or amateur players |

## B. Bootstrap detectors — pickleball labelled frames

| Source | Licence | Contents | Use for | Verdict |
|---|---|---|---|---|
| [Roboflow — "Pickleball" workspace, pickleball_combined](https://universe.roboflow.com/pickleball-xrvag) | **Unverified** | ~40.8k images, object detection (largest pickleball set found) | Ball / player detector pretraining | **Best bootstrap candidate** — confirm licence, classes and footage origin first |
| [Roboflow — pickleball-detector](https://universe.roboflow.com/pickleball-ball-detection/pickleball-detector) | Unverified | 1,267 images (Apr 2025), ball detection | Ball detector baseline | Useful if licence allows |
| [Ultralytics — pickleball-court](https://platform.ultralytics.com/boon-jefferson-brigoli/datasets/pickleball-court) | Unverified | 3,615 images, court-boundary pose / keypoints, aerial and high-angle views | Court keypoint model → calibration (FR-05) | **Useful** — high-angle views match our fixed elevated camera |
| [Roboflow forum — Pickleball Court Keypoints](https://discuss.roboflow.com/t/pickleball-court-keypoints/10685) | Unverified | ~1,135 annotated court images | Court keypoints | Secondary to the Ultralytics set; check keypoint order is consistent |
| [Roboflow — hu-space pickleball-video](https://universe.roboflow.com/hu-space/pickleball-video-pc9b0) | CC BY 4.0 | 626 images (YOLOv11 project) | Small extra detection data | Minor |
| [Roboflow — pickleball-player-detection](https://universe.roboflow.com/personal-projj/pickleball-player-detection) | Unverified | Player boxes | Player detector fine-tune | Minor — pretrained COCO person detectors are likely enough to start |
| [Roboflow — pickleball-out](https://universe.roboflow.com/dataset01-oleqm/pickleball-out) / [pickleball-in](https://universe.roboflow.com/dataset01-oleqm/pickleball-in) | CC BY 4.0 (out) | Classes: ball, line, in/out | Ball + line examples only | **Do not use the in/out labels** — officiating is out of scope |
| Other small Roboflow sets ([jeff-xqthf](https://universe.roboflow.com/jeff-xqthf/pickleball_v3), [ball-tracking-vcxpr](https://universe.roboflow.com/ball-tracking-vcxpr/ball-tracker-pczbl), [balthasars sample](https://universe.roboflow.com/balthasars-workspace/pickle-ball-detection-sample)) | Mixed / unverified | 27–hundreds of images | — | Not worth the licence checking |

## C. Transfer learning — adjacent racket sports

| Source | Licence | Contents | Use for | Verdict |
|---|---|---|---|---|
| [PadelTracker100 (Zenodo)](https://zenodo.org/records/14653706) · v2 doi:10.5281/zenodo.17020011 | CC BY 4.0 | ~100k frames, 2 matches (2022 WPT Finals); ball trajectories, player boxes, poses, shot events (6 classes) in COCO JSON | Closest analogue: small fast ball, doubles, enclosed court. Pretrain ball tracker + shot-event spotting | **Most useful transfer set.** Footage originally from YouTube/WPT — research use |
| [Padel hit detection, CVPRW 2024 (Decorte et al.)](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Decorte_Multi-Modal_Hit_Detection_and_Positional_Analysis_in_Padel_Competitions_CVPRW_2024_paper.pdf) | See paper | 5.5 h footage, 99 rallies, 2,377 labelled hits | Hit / contact detection method and evaluation design | Read; check data availability |
| [TrackNet (tennis / badminton)](https://arxiv.org/pdf/1907.03698), [TrackNetV4](https://time.griffith.edu.au/paper-sites/tracknet-v4) | Unclear ("Other") | Broadcast frames with per-frame ball position and visibility; V4 adds multi-ball, doubles, night footage | Ball-tracking architecture + pretraining | Useful for method; confirm terms before training |
| [WASB sports ball baseline](https://arxiv.org/pdf/2311.05237) | Paper | Strong baseline across ball sports, incl. a volleyball set | Ball-detection baseline to benchmark against | Read |
| [ShuttleSet (badminton)](https://arxiv.org/abs/2306.15664v3) | Licence on arXiv page — verify | Stroke-level labels from top-level matches | Shot-type taxonomy and stroke-sequence modelling | Useful for method |
| [Tennis court keypoints (HF)](https://huggingface.co/datasets/oweng/tennis_court_keypoints_dataset) / [CourtKeyNet model](https://huggingface.co/Cracked-ANJ/CourtKeyNet) | Check card | 8,841 images × 14 keypoints; CourtKeyNet trained on 140k+ badminton / tennis courts | Pretrain court-keypoint model, then fine-tune on pickleball | Useful |

## D. Footage — where real match video can come from

| Source | Status | Verdict |
|---|---|---|
| [PPA Tour terms](https://ppatour.com/about/terms/) | Footage belongs to the Tour or its broadcast partners; commercial use needs a licence. [Genius Sports](https://www.ppatour.com/ppa-signs-official-data-and-sports-betting-partnership-with-genius-sports-to-accelerate-global-growth/) holds data / video rights for 1,200+ matches a year; [PlaySight court streams](https://europe.ppatour.com/carvana-ppa-tour-announces-groundbreaking-court-streaming-partnership-with-playsight/) go to YouTube but are still Tour property | **Do not scrape.** A licence request to the PPA / Genius Sports is the route to pro footage |
| Own recordings (Chennai hub, ASCEND athletes) | Fully controllable: fixed elevated camera, consent forms, matches the supported capture profile | **Primary source for Phase I** — 1–2 matches for Release 0, then 20–30 |
| Stock footage (e.g. iStock) | Paid licence; short, edited clips | Not useful for match training |

## E. Checked and rejected

| Link | Verdict |
|---|---|
| catalog.data.gov/dataset/pickleball-courts (Seattle) | Not useful — court locations only |
| phoenixopendata.com tennis-courts-and-pickleball | Not useful — locations (CC BY) |
| detroitdata.org pickleball-courts1 | Not useful — locations, no licence, stale |
| toronto.ca backgroundfile-236730.pdf | Not useful — 2022 court list by ward |
| [Picklebot-50K / 130K (Hugging Face)](https://huggingface.co/datasets/hbfreed/Picklebot-50K/tree/main) | Not pickleball — MLB ball / strike clips |
| GitHub pipelines ([ArvanJ/Pickleball-Vision](https://github.com/ArvanJ/Pickleball-Vision), [ryjchen24/pickleball](https://github.com/ryjchen24/pickleball), others) | Code, not data — useful as reference implementations; check each repo's licence before reusing code |

---

## Suggested training plan from these sources
1. **Taxonomy and priors:** import the UVigo .sav and pklmart tables; align shot classes and zone definitions with a coach before any labelling.
2. **Court calibration:** pretrain on tennis court keypoints, fine-tune on the Ultralytics pickleball-court set, validate on our own footage (reprojection error).
3. **Players:** start with a pretrained COCO person detector + ByteTrack / BoT-SORT; fine-tune only after error analysis on our footage.
4. **Ball:** pretrain a TrackNet-style model on PadelTracker100 (+ TrackNet data if terms allow), add Roboflow pickleball frames if licensed, fine-tune on our footage.
5. **Shots / rallies:** label our own matches in CVAT using the agreed taxonomy; use PadelTracker100 shot events and ShuttleSet only for method and pretraining.
6. **Gold set:** our own footage only, split by whole match, double-annotated, frozen.
