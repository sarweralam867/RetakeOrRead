# Decisions the code had to make

The SRS, the SDD and the evaluation plan leave some points open, and in a few places
they disagree. Code cannot stay undecided, so each point below has one choice built in.

**These are the implementer's choices, not approved requirements.** Each entry says how
to change it. Before the report is written, the team should either confirm an entry and
copy it into the document it belongs to, or change the setting. Entries marked
**Decide** change what is measured or what users see and should not be left to a default.

The column "The documents" describes the versions that were reviewed (SRS 1.4 and the
SDD and evaluation plan submitted with it). The corrected versions (SRS 1.5, SDD 1.1,
evaluation plan 1.1) carry these entries; the ones marked **Decide** are listed there
as open decisions in SRS Table 12.

Code comments refer to these entries by number.

## Application behaviour

| # | The documents | What the code does | To change it |
| --- | --- | --- | --- |
| D-01 | The SDD shows the 200 response for Retake only. It is not stated whether `advice` is empty for Continue and Unsure. | `advice` is always a list holding the exact SRS Table 5 text for the decision: one message for Continue, one for Unsure, one or two for Retake. The client shows and speaks what it receives and holds no message text of its own. | `decision.py` |
| D-02 | The SDD defines one endpoint. It requires a "not ready" state but nothing reports it, and the browser needs TB for three-capture tracking but nothing returns it. | Two read-only endpoints are added: `GET /api/v1/health` (200 or 503) and `GET /api/v1/config` (limits, the four thresholds, timeouts, the repeated-blur text). | `service/app.py` |
| D-03 | The SDD names one error code, `INVALID_IMAGE`. | A fixed catalogue of 16 codes, listed in the README. Each has one HTTP status and one message written for users. Animated images are 422 `ANIMATED_IMAGE`. | `errors.py` |
| D-04 **Decide** | SDD 3.1 caps decoded images at 20 million pixels. The SRS has no such limit. Recent iPhones save 24-megapixel photos by default (5712 x 4284), which the cap rejects with 422. | The SDD's value is the default so that the build matches the document. It is a setting. | `RR_MAX_PIXELS`, for example 50000000. Memory use and decode time grow with it, so measure NFR-04 again after raising it. |
| D-05 | SDD 3.1 rejects animated images and names three colour modes. | A JPEG carrying extra pictures (gain map, depth map; Pillow calls it MPO) is a still photo: it is accepted and its first picture used. An animated PNG is rejected. Palette, bilevel, 16-bit and CMYK files are converted to RGB. Transparency is composited over white. | `imaging.py` |
| D-06 **Decide** | SDD 6.2 counts three consecutive camera captures with blur at or above TB, whatever the decision. SRS FR-03 allows flaw feedback only after Retake. Uploads and repeats are not covered. | A camera capture counts when its blur score is at or above TB. The message is shown only when the third or a later capture in the run is a Retake. An upload neither counts nor resets the run. A failed camera assessment and a capture below TB reset it. The message repeats on every further blurry Retake in the run. | `web/app.js`, function `showResult`. `RR_FEATURE_REPEATED_BLUR=0` turns the feature off. |
| D-07 **Decide** | The message for repeated blur is not defined anywhere. EXT-06 forbids any statement about a broken stabilizer. | Provisional text: "Blur was detected in three photos in a row. Try resting the phone or your arms on something steady, or hold the phone a little farther from the object." It does not mention the device. | `constants.py`, `MSG_REPEATED_BLUR`. Add the final text to SRS Table 5. |
| D-19 | NFR-06 ends the session after 15 minutes without activity. WCAG 2.2 criterion 2.2.1 (Level A) requires a warning and at least 20 seconds to extend. | One minute before the limit a dialog announces that the session is about to end. "Keep session" or Escape extends it, any number of times. Without an answer the session ends and the photo is cleared. | `RR_SESSION_INACTIVITY_S`, `RR_SESSION_WARNING_S` (at least 20) |
| D-20 | The browser waits 20 seconds; the server allows 15. Neither says when the 20 seconds start. A 10 MB photo on a slow connection can take longer than that to send. | The 20 seconds start when the upload has finished. A separate 120-second limit covers the upload. On the server, 15 seconds include queue waiting; a shorter limit for the calculation alone can be set so that one stuck photo does not time out the queue behind it. | `RR_DEADLINE_S`, `RR_JOB_TIMEOUT_S`; `/config` passes the browser values |
| D-21 | SDD 6.3 asks for private temporary upload storage, deleted within 60 seconds. | Uploads up to 1 MB stay in memory. Larger ones are spooled to a temporary file in a directory only the service account can open; the file is deleted when the request ends. The worker receives bytes over a pipe and writes nothing. Leftovers are removed at startup and by a sweeper. | `RR_SPOOL_DIR`; the Compose file puts it on a memory-only mount |
| D-23 | SDD 6.1 creates a session UUID. Nothing uses it. | The id is created and stays in the page. It is never sent: the API is stateless. Leaving the page ends the session, also when the browser keeps the page for the Back button, so a photo cannot come back that way. The speech setting belongs to the session and resets with it. | `web/app.js` |
| D-24 | "Use This Photo" has no defined effect. | It marks the photo as selected and confirms that in text and by announcement. Nothing else is called. It is available after every result. | `web/app.js` |
| D-25 | The SDD does not say how the short edge is rounded when resizing, or which way small photos are scaled. | Long edge exact, short edge rounded half up, never below 1 pixel. Shrinking uses area interpolation, enlarging uses linear. EXIF orientation is applied first. No crop, no padding. | `imaging.py`, `resized_shape` |
| D-26 | SDD 7.2 forbids a wildcard origin. | The page is served by the API itself, so no cross-origin access is needed. A browser request is accepted when its `Origin` matches the `Host` header or is listed explicitly. Credentials are never allowed. A reverse proxy must pass `Host` through unchanged. | `RR_ALLOWED_ORIGINS` |

## Data and modelling

| # | The documents | What the code does | To change it |
| --- | --- | --- | --- |
| D-08 **Decide** | DR-04 keeps "duplicates and JPEG versions of each photo" in one split but gives no way to recognise them. DR-02 to DR-04 cannot all hold when a training photo duplicates a holdout photo. | Two photos are the same when their bytes are identical, or when their 16 x 16 grey thumbnails differ by at most 4 grey levels (RMS), by at most 0.2 times the texture of the flatter one, and their aspect ratios match. Every pair is compared. Nearly uniform frames are grouped only when byte-identical. A training photo that duplicates a holdout photo is excluded from fitting and tuning and counted. These limits were set on synthetic re-encodes. | `duplicates:` and `split.cross_split_duplicates` in the config. Review `duplicate_pairs.csv` after the first manifest. |
| D-27 | DR-02 reserves 15% for tuning but does not say how it is drawn. Darkness is rare, so an unstratified draw can drift. | Stratified by the combination of the three labels. Duplicate groups move as a whole. One seed, 713, recorded in the manifest. | `split:` and `project.seed` in the config |
| D-09 | THR-01 to THR-03 state the rules but not the candidate thresholds or the tie-breaks. | Candidates are 0, every midpoint between neighbouring distinct tuning scores, and 1. Ties go to the higher threshold. Every candidate table is saved for the audit. | `research/thresholds.py` |
| D-10 **Decide** | THR-01 maximises recall with the tuning rate "at most 10%". That puts the tuning rate at almost exactly 10%, so the holdout rate lands above 10% about half the time and THR-04 reports the target as unmet. | Default `point`: the rule exactly as written. Option `wilson_upper`: the upper confidence bound of the tuning rate must be at most 10%, which leaves a margin. | `thresholds.tu_constraint` in the config. Choose before tuning, never after seeing the holdout. |
| D-11 | The SDD selects by tuning AP with a 0.005 tolerance and a speed tie-break; the plan mentions AP only. The rule is written for two candidates. The reference CPU is undecided. | The SDD's rule. With more than two candidates, every one within the tolerance of the best is a contender and the fastest contender wins. It is applied to the sizes of each pipeline first, then to the two winners. Latency is measured on the machine that runs `rr select`, which is recorded with the result. | `selection:` in the config. Run `rr select` on the reference machine. |
| D-12 | The two sharpness measures span orders of magnitude, which handicaps a linear model and tilts RQ1 towards the CNN. | The core candidates use the raw values, as documented. A log-scaled variant can be added as an extension candidate and compared on tuning data. | The commented `handcrafted_log_480` line in the config |
| D-13 | MR-05's random baseline has no Unsure state, so its decision metrics are undefined. | A positive draw is Retake, a negative one Continue. Prevalence comes from the fitting partition. One seed, recorded. | `research/evaluate.py`, `random_baseline` |
| D-14 | MR-06 asks for F1 on unrecognizability, but THR-03 defines F1 cutoffs for blur and darkness only. RQ1 needs frozen thresholds for both pipelines. | F1 is reported at TU and at a second cutoff chosen by tuning F1. That cutoff is frozen with the others and used for reporting only. Both pipeline winners get thresholds and a bundle. | `research/thresholds.py` |
| D-22 | Nothing requires it, but an audit expects it. | A photo gets exactly the same score alone and in a batch, in the service and in the evaluation, because both use one scoring routine with an order-independent sum. | `model.py` |

Three reporting additions follow from the review and need no decision: Retake precision
is reported beside recall, AP is also reported against the dataset authors' 2-vote label
as a sensitivity check, and the blur and darkness flags are scored within Retake results,
which is where they are used.

## Experiments and audits

| # | The documents | What the code does | To change it |
| --- | --- | --- | --- |
| D-15 | Plan 7.3 names a native-resolution patch model with a block-boundary feature and leaves the details open. | Whole 64 x 64 tiles from the top-left corner of the stored pixels; partial tiles dropped; no EXIF rotation, so the grid lines up with JPEG blocks. Each of the five measures is summarised by median and interquartile range over the tiles. The block feature is the mean luminance step across 8-pixel boundaries minus the mean step across neighbouring pixel boundaries. Fitted, tuned and frozen like the main model, with its own freeze record. | `native:` in the config; `research/native_patch.py` |
| D-16 | Plan 7.4 asks for a human compression review without a protocol. | A fixed, seeded sample; each photo as released and at quality 25 under blinded codes, in two sessions so that no reviewer sees both versions together. One question: is the main content recognizable? Analysed with the exact McNemar test for each reviewer and Fleiss' kappa between reviewers. The sample can be stratified. | `rr audit sample-compression` options |
| D-17 | Plan 8.1 audits lighting on 200 photos. A simple random 200 holds about 12 dark-labelled photos. | `--stratified` draws half from dark-labelled photos. Reviewers answer dim, adequate or unsure without seeing labels. Agreement with the label is reported for each label class, with Cohen's kappa. | `rr audit sample-lighting` options |
| D-18 **Decide** | Plan 8.2 does not say how three ratings combine, which agreement statistic is used, or what the audit can detect. | A photo is gradable with at least two Monk Skin Tone ratings; its level is their median; 1 to 5 and 6 to 10 form the two groups; a median of 5.5 is undecided. The comparison uses recognizable photos without a darkness label, with Fisher's exact test and Fleiss' kappa. Below 10 photos in a group the result is reported as inconclusive. | `research/audits.py`. Whether this annotation is covered by the dataset's terms and by course approval is the team's to confirm before starting. |
| D-28 **Decide** | The plan names no primary comparison and no criterion for its three research questions. | Plan 1.1, section 10.5, proposes one of each. The reports hold the numbers the criteria need: the paired bootstrap interval of the AP difference between the two frozen pipelines (RQ1, `reports/holdout`), the share of changed decisions at each JPEG quality with its Wilson interval (RQ2, `reports/jpeg`), and Fisher's exact test for the lighting comparison (RQ3, `reports/holdout`). The code computes no verdict. | The criteria are text in the plan. Confirm or change them before `rr evaluate` is run. |

## SRS 1.6 additions

| # | The documents | What the code does | To change it |
| --- | --- | --- | --- |
| D-29 | SRS 1.6 adds four flaws with advice. VizWiz has five votes for each of them, like blur and darkness. | Framing, rotation, overexposure and obstruction are positive from 2 of 5 votes (`labels.flaw_min_votes`). Each gets its own classifier and an F1-tuned threshold (TF, TR, TE, TO). Advice is Retake-only and holds at most two messages in the order blur, darkness, overexposure, obstruction, framing, rotation; `issues` lists every flag with every decision. Bundles carry schema version 2 and all eight thresholds; older bundles are refused. | `constants.py` (`FLAWS`, `MAX_ADVICE_MESSAGES`), `labels:` in the config |
| D-30 **Decide** | The plan wants the model tested on the two other VizWiz datasets, which have no quality labels. | Proxy labels only: an unanswerable most-common answer (Grounding) for unrecognizability, an answer region touching the frame edge for framing, and the release's own quality flags (Classification) where present. Reported as transfer, not accuracy. Training photos are removed first. | `research/external_data.py`, `PROXY_RULES` |
| D-31 | Commercial APIs as baselines raise cost and privacy questions. | Off by default. Cloud providers need `--allow-upload`, get dataset photos only (default sample 300), and every response is cached so no photo is sent twice. | `rr api-baseline` options |
| D-32 | Synthetic data must not leak into tuning or testing. | Synthetic copies are made from clear photos of CV training folds only; the unrecognizability model never sees one; validation folds, tuning and holdout are real. The stress test uses clear tuning photos and reports behaviour, not accuracy. | `research/augment.py`, `research/cv.py`, `research/stress.py` |
| D-33 | Cross-validation and the SDD selection rule could disagree. | CV is evidence about the choice and is reported beside it; the deployed model is still chosen by the SDD 3.5 rule. Adopting augmentation, the caption weak label or another model would be a new experiment before the freeze. | `rr cv`; `rr new-experiment` |
| D-34 | The instructor asks for Grad-CAM and saliency only. | Both for CNN bundles; a handcrafted bundle gets its standardised coefficients, which explain it exactly. The Grounding IoU uses the Grad-CAM of the negative unrecognizability logit (evidence for "recognizable"). | `research/explain.py` |

## SRS 1.7 addition: image conditions

| # | The request | What the code does | To change it |
| --- | --- | --- | --- |
| D-35 **Decide** | The instructor asks for rain, dust, water, an old photo, blur and degradation to be detected with confidence scores. Nothing says how they relate to the decision. | Six conditions are reported with every result (`conditions`, `detected_conditions`) and never change the decision, the scores, the issues or the advice: those stay the frozen model's. The page lists the detected conditions under the advice and reads them aloud with the result. On by default; `RR_FEATURE_CONDITIONS=0` turns them off. | `pipeline.py`, `service/`, `web/app.js`; settings |
| D-36 **Decide** | No real photos labelled for these conditions exist. | The model is fitted on controlled synthetic conditions added to clear photos and validated by leaving one source photo out. The packaged model starts from six scikit-image sample photos, a stand-in recorded in its provenance; `--manifest-photos` refits it on clear VizWiz fitting photos (never tuning or holdout). Each detection threshold flags at most 5% of held-out clear samples and is never below 0.5. Standardized cues are limited to plus or minus 3. | `rr conditions fit` options; `research/conditions_fit.py` |
| D-37 | What the six words mean is open. | `rain`: rain streaks in the scene. `dust`: dusty or hazy air, or specks on the lens. `water`: drops on the lens, not water in the scene. `old`: a faded, yellowed or scratched print or scan. `blurry`: out of focus or moved, independent of the model's `blur` score. `degraded`: noise, heavy compression, low resolution or banding. | `conditions.py`, `research/condition_synth.py` |
| D-38 **Decide** | A confidence needs a meaning. | The logistic output with balanced classes: the condition is treated as equally likely beforehand, so a confidence ranks photos and is not a real-world frequency. Validation on labelled real photos (`rr conditions evaluate`) is what the report should quote. | `docs/CONDITIONS.md` |

## Not built

| Item | Why |
| --- | --- |
| Per-address rate limiting | The stock Caddy image has no rate limiter. The bounded queue caps the load. Add a limit at the proxy before a public deployment. |
| EXT-03, framework comparison | Waits for faculty to confirm what is meant. |
| EXT-05, sensor fusion | Needs consented, time-matched sensor data that does not exist yet (SEC-01, SEC-03). |
| Downscaling large photos in the browser | An alternative to raising the pixel limit (D-04). It would change what the model sees, so it belongs in the documents first. |
