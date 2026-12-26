"""Retake or Read: photo feedback for blind and low-vision users.

The package has three parts:

* the shared image pipeline (``imaging``, ``features``, ``model``, ``decision``, ``bundle``,
  ``pipeline``), used unchanged by training, tuning, holdout evaluation and the deployed service;
* ``research``: the offline workflow that builds the manifest, trains and selects a pipeline,
  freezes thresholds and evaluates on the holdout;
* ``service``: the FastAPI application, its bounded queue and the inference worker process.
"""

__version__ = "1.0.0"
