"""Pooled features from a frozen pretrained CNN (SRS MR-02, SDD 3.4).

ResNet-18 with ``IMAGENET1K_V1`` weights is the core alternative pipeline: the
classification layer is replaced by an identity, so the output is the 512-value vector
after adaptive average pooling. MobileNetV3-Small and EfficientNet-B0 are available for
the EXT-01 comparison through the same code.

The standard torchvision transform is not used because it resizes and center-crops.
The input here is the full frame, already resized by ``imaging.resize_long_edge``, scaled
to [0, 1] and normalised with the ImageNet statistics. Nothing is padded: adaptive
pooling accepts any spatial size.

torch is imported lazily so that a handcrafted-only deployment does not need it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..constants import IMAGENET_MEAN, IMAGENET_STD

FEATURE_DIMS: dict[str, int] = {
    "resnet18": 512,
    "mobilenet_v3_small": 576,
    "efficientnet_b0": 1280,
}
RANDOM_WEIGHTS = "random"  # tests only: an untrained backbone with a fixed seed


def is_deep_extractor(name: str) -> bool:
    return name in FEATURE_DIMS


def _build_model(arch: str, weights_name: str | None):
    import torch
    from torchvision import models

    weights = models.get_model_weights(arch)[weights_name] if weights_name else None
    model = models.get_model(arch, weights=weights)
    if hasattr(model, "fc"):
        model.fc = torch.nn.Identity()
    else:
        model.classifier = torch.nn.Identity()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class DeepExtractor:
    """A frozen backbone that maps one RGB image to one feature vector.

    Images are processed one at a time, in training as well as at runtime, so that a
    feature never depends on which other images happened to share a batch.
    """

    def __init__(
        self,
        arch: str,
        *,
        weights: str = "IMAGENET1K_V1",
        state_dict_path: str | Path | None = None,
        random_seed: int = 0,
        num_threads: int | None = None,
    ) -> None:
        if arch not in FEATURE_DIMS:
            raise ValueError(f"unsupported backbone {arch!r}; choose one of {sorted(FEATURE_DIMS)}")
        import torch

        self._torch = torch
        self.arch = arch
        self.dim = FEATURE_DIMS[arch]
        self.weights = weights
        if num_threads:
            torch.set_num_threads(int(num_threads))

        if state_dict_path is not None:
            # A project-produced file from a verified bundle. weights_only=True refuses
            # anything that is not plain tensors.
            model = _build_model(arch, None)
            state = torch.load(str(state_dict_path), map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
        elif weights == RANDOM_WEIGHTS:
            generator_state = torch.random.get_rng_state()
            torch.manual_seed(int(random_seed))
            model = _build_model(arch, None)
            torch.random.set_rng_state(generator_state)
        else:
            model = _build_model(arch, weights)  # downloads once into the torch hub cache
        self._model = model
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def features(self, rgb: np.ndarray) -> np.ndarray:
        """Return the pooled feature vector (float64) for one resized RGB ``uint8`` image."""
        torch = self._torch
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("expected an RGB array of shape (height, width, 3)")
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(torch.float32).div_(255.0)
        tensor = (tensor - self._mean) / self._std
        with torch.inference_mode():
            output = self._model(tensor)
        vector = output.reshape(-1).to(torch.float64).numpy().copy()
        if vector.shape[0] != self.dim:
            raise RuntimeError(f"{self.arch} returned {vector.shape[0]} values, expected {self.dim}")
        return vector

    def gradient_parts(self):
        """The backbone, its last convolutional block and the normalisation, for Grad-CAM and saliency.

        Used offline by ``research.explain`` only; the service never computes gradients.
        """
        model = self._model
        layer = model.layer4 if hasattr(model, "layer4") else model.features[-1]
        return model, layer, self._mean, self._std

    def save_state_dict(self, path: str | Path) -> None:
        """Write the frozen weights so a bundle is self-contained and checksummed."""
        self._torch.save(self._model.state_dict(), str(path))
