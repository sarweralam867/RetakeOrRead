# APIs, frameworks and datasets

What the project uses, what it was compared with, and where each one sits in the code.
SRS 1.6 Appendix A holds the same lists.

## 1. Used in the project

### Runtime (the web service and the page)

| Component | Version floor | Role | Where |
| --- | --- | --- | --- |
| Python | 3.10 | Language of the service and the research code | everywhere |
| FastAPI + Pydantic | 0.115 | HTTP API, request validation, OpenAPI contract | `service/app.py` |
| Uvicorn | 0.30 | ASGI server | `rr serve` |
| python-multipart | 0.0.18 | Parses the `image` upload | `service/app.py` |
| NumPy | 1.26 | Arrays, scoring | `model.py`, `features/` |
| Pillow | 10.1 | Decoding, EXIF orientation, colour modes, JPEG re-encoding | `imaging.py`, `research/jpeg_experiment.py` |
| OpenCV (headless) | 4.8 | Resizing, Laplacian and Sobel features, synthetic flaws, SSIM; image-condition cues (morphology, Hough circles, connected components, filters, HSV; the spectrum with NumPy FFT) | `imaging.py`, `features/handcrafted.py`, `research/augment.py`, `conditions.py` |
| PyTorch + torchvision | 2.2 / 0.17 | Frozen ResNet-18 (ImageNet weights), MobileNetV3-Small, EfficientNet-B0; Grad-CAM and saliency gradients | `features/deep.py`, `research/explain.py` |
| Browser APIs | n/a | `getUserMedia` (camera), `SpeechSynthesis` (speech), `fetch` | `web/app.js` |
| Atkinson Hyperlegible Next | n/a | Typeface for low-vision readers | `web/fonts/` |
| Caddy, Docker | n/a | HTTPS reverse proxy and container | `deploy/` |

### Research pipeline

| Component | Role | Where |
| --- | --- | --- |
| pandas | Manifest, label tables, reports | `research/` |
| scikit-learn | `StandardScaler`, `LogisticRegression` (shipped model); `RandomForestClassifier`, `HistGradientBoostingClassifier` (CV comparison); `StratifiedGroupKFold` | `research/train.py`, `research/cv.py` |
| SciPy | Exact tests, rank statistics, Spearman, t distribution | `research/stats.py`, `research/cv.py`, `research/stress.py` |
| matplotlib | Every figure | `research/plots.py`, EDA, CV, stress, explain |
| PyYAML, tqdm, psutil | Configuration, progress, memory | `research/config.py`, `research/benchmark.py` |
| scikit-image (optional `[api]`) | `measure.blur_effect`, the local no-reference blur baseline | `research/api_baseline.py` |
| scikit-image sample photos (optional `[api]`) | The six clear stand-in photos the packaged condition model was fitted from | `research/conditions_fit.py` |
| boto3, requests (optional `[api]`) | Clients for Amazon Rekognition, Google Cloud Vision, Sightengine | `research/api_baseline.py` |
| pytest, ruff, Playwright, axe-core | Tests, lint, real-browser tests, WCAG checks | `tests/` |
| Jupyter (nbclient) | The EDA notebook | `notebooks/` |

### Methods implemented by the project itself

| Method | Purpose | Where |
| --- | --- | --- |
| Five handcrafted measures (luminance, dark-pixel fraction, contrast, Laplacian variance, gradient strength) | Baseline features | `features/handcrafted.py` |
| Threshold rules THR-01 to THR-03 | TL, TU and six flaw thresholds | `research/thresholds.py` |
| Wilson intervals, paired bootstrap, exact McNemar, Fisher, Cohen's and Fleiss' kappa | Statistics | `research/stats.py` |
| Corrected resampled t-test (Nadeau and Bengio 2003) | p-values across CV folds | `research/cv.py` |
| ROC-AUC (Mann-Whitney form), SSIM (Wang et al. 2004), IoU, pointing game | Metrics | `research/metrics.py`, `research/explain.py` |
| PSI and Jensen-Shannon distance | Drift between holdout and unseen sets | `research/drift.py` |
| Grad-CAM (Selvaraju et al. 2017), vanilla-gradient saliency (Simonyan et al. 2014) | Explanations of the CNN pipeline | `research/explain.py` |
| Controlled synthetic flaws (motion blur, darkening, overexposure, occluder, shift, tilt) | Augmentation and stress test | `research/augment.py` |
| Image-condition cues: dark channel prior (He et al. 2009), Immerkaer noise estimate (1996), JPEG blockiness, structure-tensor coherence, top-hat streaks and scratches, Hough drops, sepia and fading measures | Rain, dust, water, old, blurry, degraded (EXT-09) | `conditions.py` |
| Controlled synthetic conditions (rain streaks, lens drops, dusty air and specks, aged print, defocus or motion, noise/JPEG/low resolution/banding) | Fitting the condition model; its dose-response test | `research/condition_synth.py` |
| One logistic regression per condition on clipped standardized cues, thresholds at 5% of held-out clear samples | Condition confidences (`conditions_model.json`, plain JSON) | `research/conditions_fit.py` |

## 2. Datasets

| Dataset | Role in the project | Labels used |
| --- | --- | --- |
| VizWiz Image Quality Issues + VizWiz-Captions photos (23,431 train, 7,750 val) | Training (fit 85%, tune 15%) and the holdout | Five votes each for blur, darkness, overexposure, obstruction, framing, rotation, other, none; unrecognizable votes |
| VizWiz-Captions annotations | Text weak label for unrecognizability (`rr cv --captions`) | `is_precanned` captions |
| VizWiz-VQA-Grounding | Unseen test set (`rr external`), XAI check (`rr explain --grounding`) | Answers and answer-region polygons (proxy labels) |
| VizWiz-Classification | Unseen test set (`rr external`) | Categories; quality flags where the release has them (proxy labels) |

Photos of the two unseen sets that are also in the training manifest are removed before
scoring.

## 3. Image-quality APIs surveyed

`rr api-baseline` implements the four marked "baseline". The cloud ones are off by
default, need `--allow-upload`, and receive dataset photos only, never a user's photo.

| API | What it reports that matters here | Blur | Dark / bright | Framing | Rotation | Obstruction | In the project |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Amazon Rekognition `DetectLabels` (`IMAGE_PROPERTIES`, `GENERAL_LABELS`) | Sharpness, brightness, contrast 0-100 for the image, foreground and background; labels with boxes | yes | yes | from boxes at the edge | no | no | baseline `rekognition` |
| Google Cloud Vision `images:annotate` | Labels, object boxes, dominant colours; blur and under-exposure for faces only | faces only | from colours | from boxes at the edge | no | no | baseline `google` |
| Sightengine `properties`, `quality` | Sharpness, brightness, contrast; an overall quality score | yes | yes | no | no | no | baseline `sightengine` |
| scikit-image `measure.blur_effect` | No-reference blur, 0 sharp to 1 most blurred (Crete et al. 2007) | yes | (mean luminance computed alongside) | no | no | no | baseline `local` |
| Azure AI Face `detect` | Blur, exposure, noise, occlusion, head pose, quality for recognition | faces only | faces only | no | head pose | faces only | surveyed: face-only, limited access |
| Apple Vision `CalculateImageAestheticsScoresRequest`, `DetectHorizonRequest` | Overall aesthetics score, "utility" flag; horizon angle | in the score | in the score | no | horizon angle | no | surveyed: iOS/macOS only |
| Cloudinary `quality_analysis` | Focus, noise, contrast, exposure, lighting scores | yes | yes | no | no | no | surveyed: needs upload to the media library |
| pyiqa (BRISQUE, NIQE, MUSIQ, ...) | General no-reference quality scores | in the score | in the score | no | no | no | surveyed: not flaw-specific |

No surveyed API detects all six flaws or tells whether the object can be recognised, which
is why the project trains its own scores and uses the APIs as baselines only.
