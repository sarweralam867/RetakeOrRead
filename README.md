# Retake or Read

Retake or Read helps blind and low-vision photographers decide whether to take another photo.
Take a picture in the browser or upload a JPEG or PNG. The app gives a **Continue**,
**Unsure**, or **Retake** result and can read it aloud.

## Try the demo

Start in the [project directory](src/1_Code/retake-or-read/) with Python 3.10 or newer.

```sh
cd src/1_Code/retake-or-read
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` in Bash. Then run

```sh
python -m pip install -e ".[research,dev]"
rr demo-bundle --out artifacts/bundles/demo
rr serve --bundle artifacts/bundles/demo
```

Open [the app](http://127.0.0.1:8000). The demo uses generated images for training.
Use it to try the controls and hear the feedback. Its scores are unreliable on real photos.

The [project guide](src/1_Code/retake-or-read/README.md) covers the API, VizWiz experiments,
deployment, and tests. The [accessibility checklist](src/1_Code/retake-or-read/docs/ACCESSIBILITY_TESTING.md)
walks through screen reader testing.

BRAC University / CSE713 / Group 3 / [MIT license](LICENSE)
