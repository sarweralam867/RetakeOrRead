# Image conditions: rain, dust, water, old, blurry, degraded (SRS 1.7 EXT-09)

Every photo the service assesses is also analysed for six conditions. Each gets a
**confidence** from 0 to 1 and a **detected** flag. The analysis runs on the server, in
the same worker as the model, with OpenCV, NumPy and a small JSON model. No photo is
sent anywhere, and nothing is stored.

| Condition | What it means | Main evidence the code measures |
| --- | --- | --- |
| `rain` | Rain streaks in the scene | Thin, bright, elongated shapes (white top-hat), how many there are and how parallel they are; orientation coherence |
| `dust` | Dusty or hazy air, or dust specks on the lens | Dark channel (He et al. 2009, the haze prior), lifted black point, low contrast, warm-grey cast; small dark specks in smooth areas |
| `water` | Water drops on the lens | Near-perfect circles of drop size (Hough transform), circles whose inside is much softer than their surroundings, small bright highlights, uneven sharpness |
| `old` | An old, faded or yellowed photo (a print or a scan) | Sepia hue share, warmth, channel correlation (near-monochrome), faded black point, low saturation, vignetting, long thin scratches |
| `blurry` | Out of focus or moved | Laplacian variance, gradient strength, the sharpest region of an 8 x 8 grid, high-frequency share of the spectrum |
| `degraded` | Noise, heavy compression, low resolution or banding | Noise standard deviation (Immerkaer 1996), JPEG 8 x 8 blockiness at native resolution, resolution as received, gray levels in use |

The conditions are reported **beside** the decision and never change it. Continue,
Unsure and Retake, the seven scores, the issues and the advice still come only from the
frozen model and its thresholds (D-35). `blurry` is a second, independent opinion next to
the model's `blur` score; the two are not combined.

## The response

```json
{
  "decision": "Continue",
  "...": "...",
  "conditions": {
    "rain":     {"confidence": 0.947, "detected": true},
    "dust":     {"confidence": 0.091, "detected": false},
    "water":    {"confidence": 0.186, "detected": false},
    "old":      {"confidence": 0.003, "detected": false},
    "blurry":   {"confidence": 0.005, "detected": false},
    "degraded": {"confidence": 0.466, "detected": false}
  },
  "detected_conditions": ["rain"]
}
```

`detected_conditions` lists the detected ones, most confident first. The page shows them
under the advice ("Rain: 95% confidence"), lists all six in the details table, and reads
them aloud with the result. `RR_FEATURE_CONDITIONS=0` turns the analysis off; the two
fields are then absent.

## How a confidence is computed

1. **Cues.** `conditions.condition_cues` measures 28 named properties of the photo
   (`CUE_DESCRIPTIONS` in `conditions.py` explains each). Most are measured with the long
   edge at 512 pixels, noise at up to 1024 pixels and blockiness at the stored resolution,
   so the cues do not depend on the camera.
2. **Standardization.** Each cue is centred and scaled with the mean and standard deviation
   of the fitting samples, then **limited to plus or minus 3**. Without the limit a photo
   unlike every fitting sample (very dark corners, for instance) could push one condition
   to certainty through a single cue.
3. **Logistic regression.** One per condition, class-balanced, on all 28 cues. Its output
   is the confidence. Class balance means a confidence assumes the condition is as likely
   as not beforehand: it ranks photos, and it is not the frequency of the condition in the
   world.
4. **Detection threshold.** Per condition, the smallest value at or above 0.5 that flags at
   most 5% of the clear samples of held-out photos (see below).

`rr conditions analyze photo.jpg --explain` prints, for every condition, the three cues
that push its confidence most, with their sign.

## How the model was fitted

Real photos labelled for rain, dust, water drops or age do not exist in this project yet,
so the model is fitted on **controlled synthetic conditions** whose labels are exact
(`research/condition_synth.py`), the same idea as the synthetic flaws of the stress test:

- **Clear photos.** The packaged model starts from the six natural colour photos that ship
  with scikit-image (astronaut, cat, coffee, rocket, two views of a motorbike). This is a
  stand-in, recorded in the model's `provenance`. With the dataset on disk,
  `rr conditions fit --manifest-photos 2000` starts from clear VizWiz fitting photos
  instead, and `--images DIR` from any folder of clear photos.
- **Bases.** 600 random crops (some close-ups of plain areas), each with ordinary changes
  that are none of the six conditions: exposure, contrast, white balance, warm street or
  sunset light, night with a few bright lights, muted colour, wires and railings, textured
  ground, mild JPEG compression.
- **Samples.** Each base once as it is, and once per condition at a severity drawn from
  0.3 to 1; a quarter of these get a second condition on top. A share of the clean samples
  carries a trace of a condition (severity under 0.12) and stays negative. 4,200 samples.
- **Validation.** Leave one source photo out: the regressions are fitted on five of the six
  photos and scored on the sixth, in turn.

Result of the packaged model (`rr conditions fit --bases 600`, seed 713). These numbers
describe **synthetic** conditions on photos the fit did not see; they are not accuracy on
real photos.

| Condition | AUROC | Average precision | Threshold | Detected when present | Clear samples flagged |
| --- | --- | --- | --- | --- | --- |
| rain | 0.966 | 0.913 | 0.500 | 88% | 4.7% |
| dust | 0.907 | 0.838 | 0.765 | 74% | 5.0% |
| water | 0.881 | 0.721 | 0.851 | 47% | 5.0% |
| old | 0.992 | 0.972 | 0.674 | 95% | 5.0% |
| blurry | 0.989 | 0.960 | 0.500 | 95% | 4.8% |
| degraded | 0.953 | 0.913 | 0.766 | 83% | 5.0% |

## On real photos

The 117 JPEG photos of the primary dataset have no condition labels yet, so only how often
each condition is flagged can be reported, not whether the flags are right:

| | rain | dust | water | old | blurry | degraded | none of the six |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Share of the 117 photos flagged | 6.0% | 2.6% | 0.9% | 15.4% | 4.3% | 9.4% | 70.1% |

Looking at the flagged photos shows where the synthetic fit does not transfer yet:

- **old** also fires on scenes under muted or warm light (factory floors, a lecture hall,
  night streets with sodium lamps, a hazy sunset): their colour resembles a faded print;
- **rain** also fires on textured ground (gravel, concrete) and dense overhead wires;
- **blurry** fires on very dark photos and plain surfaces, which have little detail to
  measure; and a night photo with motion-blurred lights scored low, because bright lights
  keep the sharpness measures high (the EDA found the same for the model's blur cue);
- **degraded** fires on noisy night photos and heavily compressed files, which is correct.

While building this, the primary photos were looked at twice, only to see these failure
types; two generic changes followed (warm light, night, muted colour, wires and textured
ground as clear examples; the brightest-corner vignetting cue, the resolution cap and the
plus-or-minus 3 limit). Nothing was fitted or thresholded on them.

## Validating it properly

1. Label real photos for the six conditions, blind and independently, by at least two
   people: one row per photo and annotator, `image, annotator, rain, dust, water, old,
   blurry, degraded` with 0 or 1. The primary dataset is the natural first set; it holds no
   water drops and probably no rain, so add photos that do.
2. `rr conditions evaluate --labels labels.csv --images DIR` reports, per condition, AUROC,
   average precision, the share detected when present and the share flagged when absent
   (a condition counts when at least half of the annotators mark it).
3. To improve it, refit on clear photos of the target kind (`rr conditions fit --images` or
   `--manifest-photos`) and evaluate again on the labelled photos, which are never used in
   the fit.

## Commands

```bash
rr conditions analyze photo.jpg other.png            # table; --json, --explain
rr conditions fit --bases 600 --out work/conditions/conditions_model.json
rr conditions fit --manifest-photos 2000 --config config/experiment.yaml   # from clear VizWiz photos
rr conditions evaluate --labels labels.csv --images data/primary
RR_CONDITIONS_MODEL=work/conditions/conditions_model.json rr serve        # serve another model
```

`fit` writes the model (plain JSON: cue names, means, scales, coefficients, intercepts,
thresholds, provenance; no pickle) and `work/reports/conditions/fit/` with `summary.md`,
`metrics.json` and every synthetic sample's cues. `evaluate` writes `summary.md`,
`metrics.json` and `per_photo.csv`.

## Limits

- Fitted on synthetic conditions over six stand-in photos; real-photo accuracy is unknown
  until labelled photos are evaluated.
- Linear models over hand-designed cues: a condition the cues do not see (rain without
  visible streaks, dust only in the sky) is missed, and scenes that share a cue with a
  condition are flagged, as listed above.
- `water` means drops on the lens, not water in the scene (a river, a wet road).
- HEIC photos are refused by the service as before; convert them to JPEG first.
- About 0.15 to 0.2 seconds per 12-megapixel photo on one CPU core, inside the 15-second deadline.
