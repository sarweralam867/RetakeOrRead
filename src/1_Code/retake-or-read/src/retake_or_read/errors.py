"""Typed failures of the assessment pipeline and their HTTP mapping (SDD 5.3).

Every failure carries a stable machine-readable ``code``, the HTTP ``status`` from the
SDD status table and a short message written for end users. A failed request never
carries a decision or scores (SRS FR-06, IF-04).

The SDD names only ``INVALID_IMAGE``; the remaining codes are defined here
(docs/DECISIONS.md, D-03).
"""

from __future__ import annotations


class AssessmentError(Exception):
    """A controlled failure that maps to one API error response."""

    def __init__(self, code: str, status: int, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.status = status
        self.message = message
        self.retry_after = retry_after

    def to_tuple(self) -> tuple[str, int, str, int | None]:
        return (self.code, self.status, self.message, self.retry_after)


class BundleError(Exception):
    """The model bundle is missing, corrupted or violates a configuration rule (SDD 4.1, 7.2)."""


def _megabytes(n_bytes: int) -> str:
    value = n_bytes / 1_000_000
    return f"{value:g} MB"


def _megapixels(n_pixels: int) -> str:
    return f"{n_pixels / 1_000_000:g} million pixels"


# HTTP 400
def missing_image() -> AssessmentError:
    return AssessmentError(
        "MISSING_IMAGE", 400, "No image was received. Take or choose a photo and try again."
    )


def invalid_request() -> AssessmentError:
    return AssessmentError(
        "INVALID_REQUEST", 400, "The request could not be read. Send one photo in a form field named image."
    )


# HTTP 403
def forbidden_origin() -> AssessmentError:
    return AssessmentError("FORBIDDEN_ORIGIN", 403, "This site is not allowed to use the assessment service.")


# HTTP 413
def file_too_large(max_bytes: int) -> AssessmentError:
    return AssessmentError(
        "FILE_TOO_LARGE",
        413,
        f"The image file is larger than {_megabytes(max_bytes)}. Choose a smaller photo.",
    )


# HTTP 415
def unsupported_format() -> AssessmentError:
    return AssessmentError(
        "UNSUPPORTED_FORMAT", 415, "This file type is not supported. Use a JPEG or PNG photo."
    )


# HTTP 422
def invalid_image() -> AssessmentError:
    # Exact wording from the SDD 5.3 example.
    return AssessmentError("INVALID_IMAGE", 422, "The selected image could not be processed.")


def image_too_small(min_side: int) -> AssessmentError:
    return AssessmentError(
        "IMAGE_TOO_SMALL",
        422,
        f"The image is smaller than {min_side} by {min_side} pixels. Use a larger photo.",
    )


def image_too_many_pixels(max_pixels: int) -> AssessmentError:
    return AssessmentError(
        "IMAGE_TOO_MANY_PIXELS",
        422,
        f"The image has more than {_megapixels(max_pixels)}. "
        "Choose a lower camera resolution or a smaller photo.",
    )


def animated_image() -> AssessmentError:
    return AssessmentError("ANIMATED_IMAGE", 422, "Animated images are not supported. Use a still photo.")


# HTTP 500
def inference_failed() -> AssessmentError:
    return AssessmentError(
        "INFERENCE_FAILED", 500, "Something went wrong while assessing the photo. Please try again."
    )


def internal_error() -> AssessmentError:
    return AssessmentError("INTERNAL_ERROR", 500, "Something went wrong on the server. Please try again.")


# HTTP 503
def model_not_ready() -> AssessmentError:
    return AssessmentError(
        "MODEL_NOT_READY",
        503,
        "The assessment service is not ready. Please try again in a moment.",
        retry_after=5,
    )


def queue_full() -> AssessmentError:
    return AssessmentError(
        "QUEUE_FULL", 503, "The service is busy. Please try again in a few seconds.", retry_after=3
    )


# HTTP 504
def deadline_exceeded() -> AssessmentError:
    return AssessmentError(
        "DEADLINE_EXCEEDED", 504, "The assessment took too long and was stopped. Please try again."
    )
