"""Fixed design constants taken from the SRS (v1.6) and the SDD (v1.2).

Anything here is part of the frozen design. Changing a value means changing the
documents too, and for model-related values it means a new tuning run.
"""

from __future__ import annotations

# Decisions (SRS Table 3, SDD 4.1)
CONTINUE = "Continue"
UNSURE = "Unsure"
RETAKE = "Retake"
DECISIONS: tuple[str, ...] = (CONTINUE, UNSURE, RETAKE)

# Exact feedback messages (SRS Table 5, SDD 4.2)
MSG_CONTINUE = "The photo is likely recognizable."
MSG_UNSURE = (
    "The photo quality is uncertain. The existing photo can be used or another photo can be captured."
)
MSG_RETAKE_BLUR = "Hold the phone steady and try again."
MSG_RETAKE_DARK = "Try again with more light."
MSG_RETAKE_GENERAL = "The photo may not be clear enough. Please try again."
# Advice for the four further flaws (SRS 1.6, Table 5). Like the blur and darkness advice,
# it is given only with a Retake result.
MSG_RETAKE_BRIGHT = "There may be too much light or glare. Move away from the light and try again."
MSG_RETAKE_OBSTRUCTION = (
    "Something may be covering the lens or the object. Move your fingers away and try again."
)
MSG_RETAKE_FRAMING = (
    "Part of the object may be outside the photo. Hold the phone a little farther away and try again."
)
MSG_RETAKE_ROTATION = "The photo may be tilted or sideways. Hold the phone upright and try again."
MAX_ADVICE_MESSAGES = 2  # a Retake result carries at most two flaw messages

# EXT-06 repeated-blur feedback. Neither document defines this text; it is provisional
# (docs/DECISIONS.md, D-07). It must never suggest that the camera hardware is damaged.
MSG_REPEATED_BLUR = (
    "Blur was detected in three photos in a row. Try resting the phone or your arms on "
    "something steady, or hold the phone a little farther from the object."
)
REPEATED_BLUR_COUNT = 3

# Prediction targets
BLUR = "blur"
DARKNESS = "darkness"
UNRECOGNIZABILITY = "unrecognizability"
FRAMING = "framing"
ROTATION = "rotation"
OVEREXPOSURE = "overexposure"
OBSTRUCTION = "obstruction"
# Order of the score columns everywhere (classifier rows, score files, API). The first three
# are the targets of SRS 1.4; the four flaws after them were added in SRS 1.6.
TARGETS: tuple[str, ...] = (BLUR, DARKNESS, UNRECOGNIZABILITY, FRAMING, ROTATION, OVEREXPOSURE, OBSTRUCTION)
# Flaws that can produce advice, in the order their messages are given when several apply.
FLAWS: tuple[str, ...] = (BLUR, DARKNESS, OVEREXPOSURE, OBSTRUCTION, FRAMING, ROTATION)
# TL and TU determine the decision. Flaw thresholds flag individual issues.
THRESHOLD_KEYS: dict[str, str] = {
    UNRECOGNIZABILITY: "TU",
    BLUR: "TB",
    DARKNESS: "TD",
    FRAMING: "TF",
    ROTATION: "TR",
    OVEREXPOSURE: "TE",
    OBSTRUCTION: "TO",
}
# Manifest label column and VizWiz vote key per target.
LABEL_COLUMN: dict[str, str] = {
    BLUR: "blur",
    DARKNESS: "darkness",
    UNRECOGNIZABILITY: "unrecognizable",
    FRAMING: "framing",
    ROTATION: "rotation",
    OVEREXPOSURE: "overexposure",
    OBSTRUCTION: "obstruction",
}
VOTE_KEY: dict[str, str] = {
    BLUR: "BLR",
    DARKNESS: "DRK",
    FRAMING: "FRM",
    ROTATION: "ROT",
    OVEREXPOSURE: "BRT",
    OBSTRUCTION: "OBS",
}

# Input limits (SRS IF-02, SDD 3.1)
MAX_FILE_BYTES = 10_000_000  # 10 MB, decimal
MIN_SIDE_PIXELS = 64
MAX_DECODED_PIXELS = 20_000_000

# Preprocessing (SDD 3.2 to 3.4)
ALLOWED_LONG_EDGES: tuple[int, ...] = (320, 480)
ALPHA_BACKGROUND_RGB: tuple[int, int, int] = (255, 255, 255)
LUMA_WEIGHTS: tuple[float, float, float] = (0.299, 0.587, 0.114)
DARK_PIXEL_CUTOFF = 64.0  # Y < 64 on the 0-255 scale counts as a dark pixel
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

HANDCRAFTED_FEATURES: tuple[str, ...] = (
    "luminance",
    "dark_pixel_fraction",
    "contrast",
    "laplacian_variance",
    "gradient_strength",
)

# Label rules (SRS DR-05)
VOTES_PER_IMAGE = 5
BLUR_MIN_VOTES = 2
DARKNESS_MIN_VOTES = 2
UNRECOGNIZABLE_MIN_VOTES = 3
FLAW_MIN_VOTES = 2  # framing, rotation, overexposure and obstruction, like blur and darkness

# Runtime (SDD 6 and 7)
QUEUE_WAITING_SLOTS = 4
SERVER_DEADLINE_SECONDS = 15.0
BROWSER_TIMEOUT_SECONDS = 20.0
TEMP_FILE_MAX_AGE_SECONDS = 60.0
SESSION_INACTIVITY_SECONDS = 15 * 60
SESSION_WARNING_SECONDS = 60  # warn this long before expiry (WCAG 2.2 SC 2.2.1)

API_PREFIX = "/api/v1"
