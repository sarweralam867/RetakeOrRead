# Exploratory data analysis

`rr eda` describes the data before any model is trained (SRS DR-07, evaluation plan 3.4).
It writes figures, tables, findings in words and one report. This page says how to run
it, what it writes, what to present from it, and what it found in the official label files.

## Run it

Run from the project root, after `pip install -e ".[research]"`.

| Step | Command | Needs |
| --- | --- | --- |
| Labels | `rr eda --labels-only` | `train.json` and `val.json` only. A few seconds |
| Photos, first look | `rr manifest`, then `rr eda --sample 3000` | The downloaded photos. The manifest reads every photo once; the sample measures 3,000 |
| Photos, final | `rr eda` | The same. Measures the remaining photos; earlier measurements are reused |
| Other image folders | `rr eda --also NAME=FOLDER` | Any folder of JPEG or PNG files, labels not needed. May be repeated |

`rr eda` without a manifest falls back to the label analysis and says so.
`notebooks/eda.ipynb` runs the same steps and shows the results inline.

Further options: `--no-examples` skips the sheets of example photos, `--skip-image-stats`
skips the per-photo measurements, `--refresh` measures every photo again.
Folders can also be listed once in the configuration, under `paths.extra_image_folders`.

## What it writes

Everything goes to `work/eda/`.

```
eda_report.html         one file with every figure, table and finding: open it in a
                        browser, print it to PDF, or show it as it is
eda_report.md           the same report as Markdown
findings.md             the findings in words, each with what it changes in the project
eda_summary.json        the findings and the file list for programs
figures/                fig01 to fig17 as PNG, the photo sheets as JPG
tables/                 one CSV for every figure and table in the report
photo_measurements.csv  the per-photo measurements, kept between runs
```

## What to present

Each point is one slide: one figure, one sentence that states the finding with its
number, one sentence on what it changes.

| # | Point | Figure or table | Needs | What it decides |
| --- | --- | --- | --- | --- |
| 1 | The data: photos by blind people, five annotators per photo, our partitions | `dataset_overview.csv`, `integrity.csv` | Labels; photos for the file check | That the data is complete, and how it is split |
| 2 | Class balance of blur, darkness and unrecognizable | `fig01_class_balance.png` | Labels | Imbalance: Average Precision, class weights, a stratified split |
| 3 | Everything the annotators marked | `fig02_flaw_categories.png` | Labels | Framing is the most common flaw and the app has no advice for it |
| 4 | How far the annotators agree | `fig03_votes.png`, `fig04_agreement.png` | Labels | The labels are noisy, so no model can score near 100% |
| 5 | The vote rule: 3 of 5 for unrecognizable | `fig05_vote_rule.png` | Labels | Our target is stricter than the dataset authors' 2-vote rule; both are reported |
| 6 | What makes a photo unrecognizable | `fig07_unrecognizable_by_flaw.png`, `fig08_unrecognizable_by_votes.png` | Labels | How many unrecognizable photos the blur and darkness advice can reach |
| 7 | Training data against the holdout; size of each analysis group | `split_comparison.csv`, `subgroup_sizes.csv` | Labels | The holdout is comparable; subgroup intervals are wide |
| 8 | Photo sizes, shapes and formats | `fig09_dimensions.png`, `fig10_long_edge.png`, `input_limits.csv` | Photos | Whether 320 and 480 pixels are downscales; which photos the service would refuse |
| 9 | How compressed the released photos already are | `fig11_jpeg.png` | Photos | The starting point of the JPEG experiment (RQ2) |
| 10 | Whether brightness and sharpness follow the labels | `fig12_brightness_sharpness.png`, `fig13_feature_signal.png` | Photos | Whether five handcrafted measures can work, and why a CNN is compared (RQ1) |
| 11 | Duplicates and example photos | `fig16_duplicates.jpg`, `fig15_examples_*.jpg` | Photos | No photo may sit on both sides of a split |
| 12 | The findings and what each one changes | `findings.md` | Both | The closing slide |

The holdout appears only as description: its size and its label totals. Nothing from it
may choose a model or a threshold.

## Findings from the official label files

Computed with `rr eda --labels-only` on the official `train.json` and `val.json`. They
need no photos, so they will not change when the photos arrive. With the manifest, the
word "training" becomes "development" and the counts shrink by any photo the manifest
excludes.

1. **What the data is.** The label files cover 23,431 training and 7,750 validation photos, each marked by five annotators. The official test file lists 8,000 photos without labels, so the project cannot use it. The labels are clean: no missing or out-of-range vote counts and no photo listed twice.
   *What it changes:* The validation photos are the holdout. This report describes them, and nothing in it may be used to choose a model or a threshold from them.
   *Evidence:* `dataset_overview.csv`, `label_checks.csv`

2. **The labels are unbalanced.** In the training data 40.8% of photos have a blur label, 5.8% a darkness label and 9.1% are unrecognizable (2,134 photos).
   *What it changes:* A model that never says Retake would look accurate, so Average Precision, class weights and a stratified tuning split are the right tools (SRS MR-03, MR-06). The darkness label has the fewest positive photos (1,367), so its results carry the widest intervals.
   *Evidence:* `fig01_class_balance.png`, `class_balance.csv`

3. **What the annotators marked.** The most common flaws are framing (55.2%), blur (40.8%) and rotation (17.0%), counted from two of five votes. 48.4% of photos have at least two 'no flaw' votes.
   *What it changes:* The app gives specific advice for blur and darkness only. Framing problems, the most common of all, get none: a limitation the evaluation plan already names and the slides should state.
   *Evidence:* `fig02_flaw_categories.png`, `category_prevalence.csv`

4. **The annotators agree only partly.** Fleiss' kappa is 0.41 for blur, 0.27 for darkness and 0.37 for unrecognizable (0 is agreement by chance, 1 is full agreement). On blur, 22.7% of photos split the annotators 2 to 3; on unrecognizable, 9.8%.
   *What it changes:* Part of every label is disagreement between people, which no model can learn. Scores well below 100% are expected, and these agreement values belong beside the model results.
   *Evidence:* `fig03_votes.png`, `fig04_agreement.png`, `agreement.csv`

5. **The vote rule sets the target.** With the project's 3-vote rule 9.1% of training photos are unrecognizable; with the dataset authors' 2-vote rule it is 15.2%. 1,424 photos have exactly 2 votes and change sides between the two rules.
   *What it changes:* Published scores use the 2-vote label, so they are reference points and not direct comparisons. Average Precision is reported against both labels (evaluation plan 3.3).
   *Evidence:* `fig05_vote_rule.png`, `vote_rule.csv`

6. **Blur and darkness as warning signs.** Darkness is the stronger warning sign, blur the more frequent one. 39.4% of photos with a darkness label are unrecognizable, against 16.5% of photos with a blur label and 9.1% of all photos. When all five annotators mark darkness, 78% of the photos are unrecognizable; for blur it is 24%.
   *What it changes:* Both scores matter for the advice: one reaches more photos, the other is more often decisive. The rarer of the two has few examples to learn from, which is what the class weights are for.
   *Evidence:* `fig07_unrecognizable_by_flaw.png`, `fig08_unrecognizable_by_votes.png`, `unrecognizable_by_flaw.csv`

7. **How far the advice reaches.** Blur and darkness advice can reach 87.2% of unrecognizable training photos: 61.9% have only a blur label, 13.4% only a darkness label and 11.9% both. The other 12.8% (273 photos) can only get the general retake message; framing is marked on 67% of them.
   *What it changes:* The two advice messages cover most of the problem. No specific advice exists for overexposure (31% unrecognizable, on 18% of unrecognizable photos) and obstruction (35% unrecognizable, on 14% of unrecognizable photos): a limitation to state now, and the first candidates if the advice is ever extended.
   *Evidence:* `fig07_unrecognizable_by_flaw.png`, `advice_coverage.csv`, `flaws_without_advice.csv`

8. **The holdout is comparable.** The holdout resembles the training data: blur 40.8% against 42.3%, darkness 5.8% against 6.1% and unrecognizable 9.1% against 9.7%. The largest gap is 1.5 percentage points (blur). For blur the gap is larger than sampling alone would usually produce (p = 0.017), but it is small.
   *What it changes:* Nothing suggests the holdout is a different population. Baselines that need a prevalence take it from the fitting partition, as planned, and the holdout stays closed until the models are frozen.
   *Evidence:* `split_comparison.csv`, `fig01_class_balance.png`

9. **The audit subgroups are small.** The holdout has 192 dark and unrecognizable photos, 96 of them without a blur label, and 284 dark but recognizable photos. A recall of 80% measured on 96 photos has a 95% interval of about ±8 percentage points; on 192 photos, ±6.
   *What it changes:* Subgroup results need their intervals beside them and cannot carry a strong claim (evaluation plan 9 and 10.4).
   *Evidence:* `subgroup_sizes.csv`

## Reading the photo part

- **Samples.** With `--sample`, compression, brightness and sharpness are measured on a
  random sample drawn in proportion from every partition and label combination. The
  report says so at its top. File facts (sizes, formats, duplicates) always cover every photo.
- **Example sheets.** These are private photos from people's homes. Look at every
  example before it goes on a slide and replace any that shows a person, an address, a
  card or a screen. `tables/example_photos.csv` lists the files used. Examples come from
  fitting and tuning photos only.
- **Duplicates.** `fig16_duplicates.jpg` shows the pairs most worth checking: those with
  a holdout photo first, then the flattest photos, where the matching rule is least
  reliable. If two different photos were matched, raise `duplicates.min_texture` in the
  configuration and rebuild the manifest (docs/DECISIONS.md, D-08).
- **The AUC of a single measure** describes the data. It is not a model, it is computed
  on fitting and tuning photos, and it does not replace the tuning comparison of MR-04.
- **Other image folders** are measured with the same code and set beside the development
  photos. No label is compared, so a similar distribution does not show that a model
  would behave the same there.

## The code

`src/retake_or_read/research/eda/`, in the order a run uses it:

| Module | What it does |
| --- | --- |
| `data.py` | The label table, from the manifest or from the two label files alone |
| `labels.py` | Tables from the votes: class balance, agreement, vote rule, overlap, what makes a photo unrecognizable, development against holdout, subgroup sizes |
| `photos.py` | Tables from the files: integrity, sizes, input limits, duplicates; the per-photo measurements and their cache; the JPEG quality estimate |
| `signal.py` | How well each measure alone separates each label (AUC), and how the measures correlate |
| `sheets.py` | Contact sheets of example photos and of duplicate pairs |
| `collections.py` | Any other folder of images, measured the same way |
| `figures.py` | Every figure |
| `findings.py` | The findings in words, assembled from the numbers of the run |
| `report.py` | The Markdown report and the self-contained HTML report |
| `runner.py` | `run_eda`: all of the above in one call; what `rr eda` and the notebook use |

Tests: `tests/test_eda.py` checks the label tables against values worked out by hand,
runs the whole analysis on generated pictures, executes the notebook, and, when the
official label files are present, checks the numbers quoted above.
