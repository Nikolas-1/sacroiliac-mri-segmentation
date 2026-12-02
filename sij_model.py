"""Inference with the nine checkpoints produced by notebook 03."""

from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS = Path(__file__).resolve().parent / "models" / "resnet34-imagenet"


class UNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        height, width = image.shape[-2:]
        image = (image - self.mu) / self.sd
        pad_h, pad_w = (-height) % 32, (-width) % 32
        image = F.pad(image, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))
        logits = self.net(image)
        return logits[..., pad_h // 2:pad_h // 2 + height, pad_w // 2:pad_w // 2 + width]


class CPUEnsemble:
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __iter__(self):
        # Reuse one network to keep the hosted CPU process within its memory budget.
        model = UNetEncoder().eval()
        for path in self.paths:
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            yield model


def load_models(device, weights=WEIGHTS):
    paths = [weights / f"fold{index}.pt" for index in range(9)]
    if any(not path.is_file() or path.stat().st_size < 1_000_000 for path in paths):
        raise ValueError("Faltan pesos del ensamble. Descarga los nueve checkpoints con Git LFS.")
    if device == "cpu":
        torch.set_num_threads(2)
        return CPUEnsemble(paths)
    models = []
    for path in paths:
        model = UNetEncoder()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model.eval().to(device))
    return models


@torch.inference_mode()
def segment(voxels, models, device, progress=None):
    centers = np.arange(len(voxels))
    neighbors = np.clip(centers[:, None] + np.array([-1, 0, 1]), 0, len(voxels) - 1)
    total = torch.zeros(voxels.shape, dtype=torch.float32, device=device)
    batch_size = 4
    if device == "cpu":
        height, width = voxels.shape[1:]
        batch_size = max(1, min(batch_size, 4 * 512**2 // (height * width)))
    for index, model in enumerate(models, 1):
        for start in range(0, len(voxels), batch_size):
            stop = start + batch_size
            batch = torch.from_numpy(voxels[neighbors[start:stop]]).to(device)
            total[start:stop] += model(batch).sigmoid()[:, 0]
        if progress is not None:
            progress(index, len(models))
    return (total / len(models) > 0.5).cpu().numpy().astype(np.uint8)
