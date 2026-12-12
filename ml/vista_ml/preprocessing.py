"""Versioned preprocessing shared by transfer training and real inference."""

import numpy as np
import torch

from vista_ml.dataset import prepare_frames


def prepare_for_model(frames, entry):
    kind = entry.get("preprocessing", "legacy_imagenet_resize")
    if kind == "legacy_imagenet_resize":
        return prepare_frames(frames, entry["size"])
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    if kind == "mobilenet_imagenet1k_v1" and entry["size"] == 224:
        from torchvision.models import MobileNet_V3_Small_Weights

        return MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()(x)
    if kind == "r3d18_kinetics400_v1" and entry["size"] == 112:
        from torchvision.models.video import R3D_18_Weights

        return R3D_18_Weights.KINETICS400_V1.transforms()(x).permute(1, 0, 2, 3)
    raise ValueError("Unknown preprocessing or incompatible input size")
