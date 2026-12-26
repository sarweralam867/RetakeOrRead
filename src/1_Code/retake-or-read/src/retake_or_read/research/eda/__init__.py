"""Exploratory data analysis before model training (SRS DR-07, evaluation plan 3.4).

    rr eda --labels-only     label analysis from the two official JSON files (seconds)
    rr manifest              reads every photo once
    rr eda                   label and photo analysis, written to <work_dir>/eda

The package, in the order a run uses it:

* ``data``         the label table, from the manifest or from the label files alone
* ``labels``       tables from the votes: class balance, agreement, overlap, what makes a
                   photo unrecognizable, development against holdout, subgroup sizes
* ``photos``       tables from the files: integrity, sizes, input limits, compression,
                   and the per-photo measurements (cached)
* ``signal``       how well each measure alone separates each label
* ``sheets``       contact sheets of example photos and duplicate pairs
* ``collections``  any other folder of images, measured the same way
* ``figures``      every figure
* ``findings``     the findings in words, built from this run's numbers
* ``report``       the Markdown report and the self-contained HTML report
* ``runner``       ``run_eda``: all of the above in one call

Charts describe the development photos (fitting and tuning). Holdout rows appear as
description only and must not influence a model or a threshold.
"""

from .runner import run_eda, summary_text

__all__ = ["run_eda", "summary_text"]
