# Retake or Read

Take a photo or upload one to check whether someone is likely to recognize its subject.
The browser can read the result aloud, so blind and low-vision photographers can
check the shot while they still have a chance to retake it.

- **Continue** means the subject is likely recognizable.
- **Unsure** means the model can't give a clear answer.
- **Retake** comes with up to two suggestions based on the problems the model found.

A photo can have visible blur and still get a **Continue** result. The model scores
recognizability separately from blur, darkness, overexposure, obstruction, framing,
and rotation. [Image conditions](docs/CONDITIONS.md) are reported separately too.

This is Group 3's CSE713 project at BRAC University. See the
[design decisions](docs/DECISIONS.md) for how we interpreted the requirements and the
[accessibility checklist](docs/ACCESSIBILITY_TESTING.md) for manual screen reader tests.

## Run the demo

Use Python 3.10 or newer. Run the commands in this guide from
`src/1_Code/retake-or-read/`. The demo needs no VizWiz data.

```bash
python -m venv .venv
source .venv/bin/activate
```

In PowerShell, use `.\.venv\Scripts\Activate.ps1` for the activation step.

```bash
python -m pip install -e ".[research,dev]"
rr demo-bundle --out artifacts/bundles/demo
rr serve --bundle artifacts/bundles/demo
```

Open [the app](http://127.0.0.1:8000) and try a photo. The demo model trains on
generated images, so its feedback on real photos is unreliable. To use a phone
camera, [set up HTTPS](#running-the-service).

You can also send a photo directly to the API.

```bash
curl -F "image=@photo.jpg" http://127.0.0.1:8000/api/v1/assess
```

```json
{
  "request_id": "req_c786b468514b49c7b9e47d8a208866b3",
  "decision": "Continue",
  "scores": {"blur": 0.744, "darkness": 0.0884, "unrecognizability": 0.3951, "framing": 0.3054,
             "rotation": 0.4937, "overexposure": 0.0004, "obstruction": 0.917},
  "issues": ["blur", "obstruction", "rotation"],
  "advice": ["The photo is likely recognizable."],
  "model_version": "0.0.0-synthetic-demo",
  "conditions": {"rain": {"confidence": 0.308, "detected": false}, "dust": {"confidence": 0.0472, "detected": false},
                 "water": {"confidence": 0.0171, "detected": false}, "old": {"confidence": 0.0, "detected": false},
                 "blurry": {"confidence": 0.9994, "detected": true}, "degraded": {"confidence": 0.277, "detected": false}},
  "detected_conditions": ["blurry"]
}
```

(A blurred photo through the demo model; numbers shortened here, the API returns them unrounded.)

The conditions are reported beside the decision and never change it. To analyse photos
without the service:

```bash
rr conditions analyze photo.jpg --explain   # each condition's confidence and the cues behind it
```

## The research workflow

### 1. Get the data

```bash
pip install -e ".[research,deep,dev]"      # deep adds PyTorch for the ResNet-18 pipeline
python scripts/download_vizwiz.py          # labels, 23,431 training and 7,750 validation photos
```

The two unseen test sets are downloaded by hand from vizwiz.org (VizWiz-VQA-Grounding and
VizWiz-Classification) into `data/vizwiz_grounding/` and `data/vizwiz_classification/`;
`paths.external` in `config/experiment.yaml` names their files, and `paths.captions` the
VizWiz-Captions annotation file of the training photos (for `rr cv --captions`). Photos that are also in
the training manifest are removed automatically.

The script resumes interrupted downloads, prints the size of each file before fetching it
and checks the result against the counts in the SRS. `--only annotations` fetches the
labels alone, which is enough for `pytest tests/test_official_annotations.py`.
The official test split is not used: its labels are withheld.

The first `rr extract` downloads the ResNet-18 ImageNet weights through torchvision.

### 2. Run it

The workflow uses `config/experiment.yaml`. Run `rr run-all` for steps 1 through 8, or run each command separately.

| Step | Command | What it does | SRS |
| --- | --- | --- | --- |
| 1 | `rr manifest` | Reads the official JSON labels, measures every photo, groups duplicates, fixes the 85/15 split and audits it | DR-01 to DR-06 |
| 2 | `rr eda` | Exploratory analysis: figures, tables, written findings and a report. Labels (class balance, annotator agreement, what makes a photo unrecognizable) and photos (sizes, compression, brightness, sharpness, duplicates, examples) | DR-07 |
| 3 | `rr extract` | Features of every candidate for the fitting and tuning photos. Checkpointed; resumes if interrupted | MR-01, MR-02, MR-04 |
| 4 | `rr train` | Scaler and seven class-weighted logistic regressions per candidate, one per target | MR-03 |
| 5 | `rr select` | Picks the long-edge size per pipeline, then the pipeline, on tuning data | MR-04 |
| 6 | `rr thresholds` | TL, TU and the flaw thresholds TB, TD, TE, TO, TF and TR on tuning data, with the full candidate tables | THR-01 to THR-03 |
| 7 | `rr freeze` | Writes the model bundles and the freeze record | THR-03 |
| 8 | `rr evaluate` | Holdout evaluation of the frozen models and the random baseline | MR-05, MR-06, THR-04 |
| 9 | `rr jpeg` | JPEG quality 95, 75, 50 and 25 against the released photos | plan 7.1, 7.2 |
| 10 | `rr native` | Native-resolution patch model with the block-boundary ablation | plan 7.3 |
| 11 | `rr external` | The frozen model on unseen Grounding and Classification photos: decisions, issues, PSI and JSD against the holdout, proxy-label AP and F1 | DR-08, MR-07; plan 11 |
| 12 | `rr api-baseline --provider local` | Existing image-quality APIs as baselines, paired with the frozen model. Cloud providers need `--allow-upload` | EXT-08; plan 12 |
| 13 | `rr cv --augment --captions` | Stratified group 5-fold CV: C sweep, random forest, gradient boosting, hybrid, ensemble, training with synthetic-flaw copies, and the VizWiz-Captions weak label | MR-09, EXT-07; plan 14 |
| 14 | `rr stress` | Dose-response of the frozen model to six controlled synthetic flaws | DR-09; plan 13 |
| 15 | `rr explain --grounding 200` | Grad-CAM and saliency maps; IoU and pointing game against human answer regions | MR-08; plan 15 |
| 16 | `rr conditions fit --manifest-photos 2000` | Refits the image-condition model on synthetic rain, dust, drops, ageing, blur and degradation added to clear fitting photos. `rr conditions evaluate --labels … --images …` measures it on labelled real photos | EXT-09; `docs/CONDITIONS.md` |

You can start [exploring the labels](docs/EDA.md) while the photos download.

```bash
python scripts/download_vizwiz.py --only annotations
rr eda --labels-only         # seconds: the label analysis from the two JSON files
rr manifest                  # once the photos are downloaded: reads each photo once
rr eda                       # adds the photo analysis. --sample 3000 gives a quick first pass
rr eda --also own=data/own_photos    # describes another folder of images beside the dataset
```

Before step 7 the holdout is closed to modelling: `rr extract` caches fitting and tuning
features only, and `rr evaluate`, `rr jpeg` and `rr native` refuse to run. The manifest
and the EDA tables do describe holdout photos (sizes, label totals), but nothing from
them reaches a model or a threshold. After step 7 nothing can be retuned:
`rr thresholds` and `rr freeze` refuse to run, and `rr evaluate` refuses if the
configuration, the manifest or a bundle has changed since the freeze. To start over
deliberately, `rr new-experiment --reason "..."` archives the freeze and its reports with
the reason. Every read of the holdout is logged in `work/freeze/holdout_access_log.jsonl`.

### 3. Results

| Folder | Contents |
| --- | --- |
| `work/manifest/` | `manifest.csv` (one row per photo), `audit.json`, `duplicate_pairs.csv` |
| `work/eda/` | `eda_report.html` (one file, figures embedded), `eda_report.md`, `findings.md`, `figures/`, `tables/` |
| `work/selection/` | `selection.md`: every candidate's tuning AP and latency, and why the winner won |
| `work/thresholds/<model>/` | `thresholds.json` and one candidate table per threshold, for the audit |
| `work/freeze/` | `freeze_record.json`, the holdout access log, archives of earlier experiments |
| `work/reports/holdout/` | `summary.md`, `metrics.json` (every value with its counts), per-photo predictions |
| `work/reports/jpeg/`, `native/` | `summary.md`, `metrics.json`, decision transitions; SSIM per JPEG quality |
| `work/reports/external/<dataset>/` | `summary.md`, `predictions.csv`; `external/metrics.json` for both sets |
| `work/reports/api_baseline/<provider>/` | `summary__<split>.md`, scores, cached API responses |
| `work/reports/cv/`, `stress/`, `explain/` | `summary.md`, `metrics.json` and the figures |
| `artifacts/bundles/<model>/` | One bundle per frozen model; `deployed/` is a copy of the selected one |

A bundle is three or four files: `model_config.json` (preprocessing, thresholds,
provenance), `classifiers.npz` (plain arrays, no pickle), `backbone.pth` (CNN bundles
only) and `MANIFEST.json` with a SHA-256 for each. `rr verify-bundle <dir>` checks one.

### 4. Audits and measurements

```bash
rr audit sample-compression --n 100 --unrecognizable-share 0.5   # then: analyze-compression --ratings a.csv b.csv
rr audit sample-lighting --n 200 --stratified                     # then: analyze-lighting --ratings a.csv b.csv
rr audit sample-skin --n 500                                      # then: analyze-skin --ratings a.csv b.csv c.csv
rr benchmark --bundle artifacts/bundles/deployed --images data/vizwiz/val \
             --url http://127.0.0.1:8000/api/v1/assess            # NFR-03, NFR-04, EXT-02
```

Each `sample-*` command writes blinded copies, rating sheets and a `PROTOCOL.md` to
`work/audits/`. Reviewers never see labels or predictions.

### Dry run without the dataset

```bash
rr synth-data data/synthetic --n-train 600 --n-val 240 --n-external 150
rr run-all --config config/synthetic.yaml
rr jpeg    --config config/synthetic.yaml
rr native  --config config/synthetic.yaml
rr external --config config/synthetic.yaml
rr cv --augment --captions --config config/synthetic.yaml
rr stress  --config config/synthetic.yaml
rr api-baseline --provider local --config config/synthetic.yaml
```

These commands exercise the main workflow and several experiments on generated images. Reports and bundles made this way are
marked as synthetic, and so is the page when it serves such a bundle.

## Running the service

```bash
rr serve --bundle artifacts/bundles/deployed                     # this machine only
rr serve --host 0.0.0.0 --ssl-certfile cert.pem --ssl-keyfile key.pem   # phone on the same network
```

A phone browser only opens the camera on a page it trusts, so the certificate must be one
the phone accepts (SRS IF-08). For a class demo, a certificate from a local authority
installed on the phone works; for anything public, use the Compose file below, which
obtains a real certificate.

Run one process. The queue and the inference worker live in it, so several server
processes would each load a model and each keep a queue.

### With Docker

```bash
cp .env.example .env        # set RR_DOMAIN and RR_BUNDLE_MANIFEST_SHA256
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
```

The image runs as an unprivileged user on a read-only file system. The bundle is mounted
read-only and uploads are spooled to memory only. Caddy terminates HTTPS in front of it.

### Settings

All optional. `.env.example` lists them with comments.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RR_BUNDLE_DIR` | `artifacts/bundles/deployed` | The frozen bundle to serve |
| `RR_BUNDLE_MANIFEST_SHA256` | none | Printed by `rr freeze`. When set, any other bundle is refused |
| `RR_MAX_FILE_BYTES`, `RR_MIN_SIDE`, `RR_MAX_PIXELS` | 10,000,000; 64; 20,000,000 | Input limits. See D-04 in `docs/DECISIONS.md` for the pixel limit |
| `RR_QUEUE_SIZE` | 4 | Requests that may wait while one runs |
| `RR_DEADLINE_S` | 15 | Seconds per request, including waiting |
| `RR_JOB_TIMEOUT_S` | same as the deadline | Compute time allowed for one photo |
| `RR_ALLOWED_ORIGINS` | none | Extra origins, comma-separated. A wildcard is refused |
| `RR_FEATURE_REPEATED_BLUR` | 1 | The three-capture blur feedback of EXT-06 |
| `RR_FEATURE_CONDITIONS` | 1 | Rain, dust, water, old, blurry and degraded with every result (EXT-09). 0 turns it off |
| `RR_CONDITIONS_MODEL` | the packaged model | Another condition model, written by `rr conditions fit` |
| `RR_SESSION_INACTIVITY_S`, `RR_SESSION_WARNING_S` | 900; 60 | Browser session limit and the warning before it |
| `RR_SPOOL_DIR` | a private folder under the temp directory | Where uploads above 1 MB are spooled |
| `RR_TORCH_THREADS`, `RR_LOG_LEVEL` | all; INFO | |

## API

| Method and path | Purpose |
| --- | --- |
| `POST /api/v1/assess` | Assess one photo. `multipart/form-data` with one file field named `image` |
| `GET /api/v1/health` | 200 when the model is loaded, verified and warmed up; otherwise 503 |
| `GET /api/v1/config` | Limits, thresholds and timeouts for the browser client |
| `GET /api/v1/openapi.json` | The contract as OpenAPI |

A failure never carries a decision or scores:

```json
{"request_id": "req_...", "error": {"code": "INVALID_IMAGE", "message": "The selected image could not be processed."}}
```

| Status | Codes | When |
| --- | --- | --- |
| 400 | `MISSING_IMAGE`, `INVALID_REQUEST` | No `image` file field, or a body that is not valid multipart |
| 403 | `FORBIDDEN_ORIGIN` | A browser request from another site |
| 404, 405 | `NOT_FOUND`, `METHOD_NOT_ALLOWED` | An unknown API path, or a method other than POST on `/assess` |
| 413 | `FILE_TOO_LARGE` | More than 10 MB |
| 415 | `UNSUPPORTED_FORMAT` | Not JPEG or PNG, judged by the file's content |
| 422 | `INVALID_IMAGE`, `IMAGE_TOO_SMALL`, `IMAGE_TOO_MANY_PIXELS`, `ANIMATED_IMAGE` | Corrupted, under 64 pixels on a side, over the pixel limit, or animated |
| 500 | `INFERENCE_FAILED`, `INTERNAL_ERROR` | The model or the server failed |
| 503 | `MODEL_NOT_READY`, `QUEUE_FULL` | Still loading or bundle invalid; or five requests already in the system. `Retry-After` is set |
| 504 | `DEADLINE_EXCEEDED` | No result within 15 seconds. The worker is stopped and replaced |

Any other HTTP error the web framework raises comes back in the same envelope with the
code `REQUEST_FAILED`. Scores are returned unrounded. They rank photos; they are not
probabilities.

## Tests

```bash
pytest                      # everything that can run on this machine
pytest -m "not slow"        # skips the full workflow runs (command line and CNN)
ruff check . && ruff format --check .
```

| Tests | Need | Otherwise |
| --- | --- | --- |
| `tests/test_deep.py` | `pip install -e ".[deep]"` | skipped |
| `tests/test_browser.py` | `pip install -e ".[browser]"` and Chrome, or `playwright install chromium` | skipped |
| the test that runs `notebooks/eda.ipynb` | `pip install -e ".[notebook]"` | skipped |
| the axe-core test in `tests/test_browser.py` | `RR_AXE_PATH=/path/to/axe.min.js` (from the `axe-core` npm package) | skipped |
| `tests/test_official_annotations.py` and the official-files test in `tests/test_eda.py` | the label files in `data/vizwiz/annotations`, or `RR_ANNOTATIONS_DIR` | skipped |

The CNN tests use an untrained backbone with a fixed seed, so they need no download and
say nothing about model quality. `requirements-tested.txt` lists the library versions
the suite was run with.

## Layout

```
config/experiment.yaml        every research setting, with the SRS reference for each
config/synthetic.yaml         the dry run
src/retake_or_read/
  constants.py                messages, limits and vote rules from the SRS and SDD
  imaging.py                  validation, decoding, orientation, resizing
  features/                   handcrafted measures; frozen CNN features
  model.py  decision.py       scoring; Continue, Unsure, Retake and the advice
  conditions.py               rain, dust, water, old, blurry, degraded: cues and confidences
  conditions_model.json       the packaged condition model (plain JSON)
  bundle.py  pipeline.py      the checksummed model bundle; bytes to decision in one path
  research/                   manifest, training, selection, thresholds, freeze,
                              evaluation, experiments, audits, benchmark
  research/external*.py       unseen Grounding and Classification sets; drift.py: PSI, JSD
  research/api_baseline.py    Rekognition, Cloud Vision, Sightengine and local baselines
  research/cv.py              k-fold CV, model sweep, hybrid, ensemble, augmentation
  research/augment.py         controlled synthetic flaws; stress.py: the stress test
  research/condition_synth.py synthetic conditions; conditions_fit.py: fit and evaluate
  research/explain.py         Grad-CAM and saliency maps
  research/eda/               the exploratory analysis: label tables, photo tables,
                              figures, findings, report (see docs/EDA.md)
  service/                    FastAPI app, supervisor, inference worker, upload spool, logs
  web/                        the browser client: index.html, app.js, styles.css, font
  cli.py                      the rr command
tests/                        one file per area; test names carry the requirement they check
deploy/                       Dockerfile, docker-compose.yml, Caddyfile
scripts/download_vizwiz.py    dataset download
notebooks/eda.ipynb           the EDA step by step, for Jupyter or Colab
docs/                         EDA.md, DECISIONS.md, TRACEABILITY.md, ACCESSIBILITY_TESTING.md,
                              APIS_AND_FRAMEWORKS.md, CONDITIONS.md
```

The service and the research code score a photo through the same `AssessmentPipeline`,
so the model that is evaluated is the model that is served.

## Known limits

- **Model results.** Check the dataset and model version in each run before citing scores. Synthetic runs only test the workflow.
- **Duplicate detection** was calibrated on synthetic re-encodes. After the first
  `rr manifest`, read `work/manifest/duplicate_pairs.csv` and `audit.json`. `rr eda` draws
  the pairs most worth checking in `figures/fig16_duplicates.jpg`: on generated pictures the
  rule matched some different, almost uniform frames. If that happens on the photos, raise
  `duplicates.min_texture` and rebuild the manifest.
- **The 20-megapixel limit** of the SDD rejects the 24-megapixel photos recent iPhones
  save by default. It is a setting; see D-04.
- **Camera captures are video frames.** The page asks the camera for 1920 x 1080 and
  encodes the frame as JPEG in the browser. The dataset holds photos taken with a phone's
  camera app. Results on the holdout do not transfer automatically to the camera path.
- **No per-address rate limit.** The bounded queue caps the load; a public deployment
  should add a limit at the proxy.
- **Speech** uses the browser's own voices and depends on the device.
- **Proxy labels on the unseen sets** (an unanswerable question, an answer region at the
  frame edge) are not quality labels. They describe transfer, not accuracy.
- **Synthetic flaws** are added to clear photos only and never decide unrecognizability.
  The stress test describes behaviour; accuracy comes from the human labels.
- **Image conditions** were fitted on synthetic conditions over six stand-in photos. On real
  photos they also flag look-alikes (muted or warm light as an old photo, gravel and wires as
  rain, dark or plain scenes as blurry). Their accuracy is unknown until labelled photos are
  evaluated; `docs/CONDITIONS.md` says how.

## Licenses

The code uses the [MIT license](../../../LICENSE). Atkinson Hyperlegible Next ships
under the [SIL Open Font License 1.1](src/retake_or_read/web/fonts/OFL.txt).
VizWiz photos and annotations have their own terms.
