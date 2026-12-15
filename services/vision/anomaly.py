"""PatchCore-style surface anomaly scorer and heatmap generator."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import models, transforms

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
BANK_PATH = ARTIFACTS_DIR / "patchcore_bank.npz"
HEATMAPS_DIR = Path(__file__).resolve().parent / "static" / "heatmaps"

_IMAGENET_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class WideResNetPatchExtractor:
    """Extracts multi-scale L2-normalized patch embeddings from WideResNet-50-2."""

    def __init__(self, device: Optional[str] = None) -> None:
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        backbone = models.wide_resnet50_2(
            weights=models.Wide_ResNet50_2_Weights.DEFAULT
        )
        backbone.eval().to(self.device)
        self.backbone = backbone
        self._features: dict[str, torch.Tensor] = {}

        def _hook(name: str):
            def fn(_mod, _inp, out):
                self._features[name] = out.detach()
            return fn

        self.backbone.layer2.register_forward_hook(_hook("layer2"))
        self.backbone.layer3.register_forward_hook(_hook("layer3"))

    @torch.no_grad()
    def extract_patches(self, image: Image.Image) -> tuple[np.ndarray, tuple[int, int]]:
        """Return (N_patches, D) L2-normalized embeddings and spatial (H, W) grid."""
        tensor = _IMAGENET_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(self.device)
        _ = self.backbone(tensor)
        f2 = self._features["layer2"]  # (1, 512, 28, 28)
        f3 = self._features["layer3"]  # (1, 1024, 14, 14)
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        combined = torch.cat([f2, f3_up], dim=1)  # (1, 1536, 28, 28)
        combined = F.avg_pool2d(combined, kernel_size=3, stride=1, padding=1)
        h, w = combined.shape[-2], combined.shape[-1]
        patches = combined.squeeze(0).permute(1, 2, 0).reshape(-1, combined.shape[1])
        patches = F.normalize(patches, dim=1)
        return patches.cpu().numpy().astype(np.float32), (h, w)


class PatchCoreScorer:
    """Nearest-neighbor patch anomaly scorer + PNG heatmap overlay renderer."""

    def __init__(
        self,
        memory_bank: np.ndarray,
        dist_low: float,
        dist_high: float,
        extractor: Optional[WideResNetPatchExtractor] = None,
    ) -> None:
        self.memory_bank = memory_bank.astype(np.float32)  # (M, D), unit-norm
        self.dist_low = float(dist_low)
        self.dist_high = float(dist_high)
        self.extractor = extractor or WideResNetPatchExtractor()

    @classmethod
    def load(cls, bank_path: Path = BANK_PATH) -> Optional["PatchCoreScorer"]:
        """Load PatchCore memory bank from disk, or return None if missing."""
        if not bank_path.exists():
            return None
        data = np.load(bank_path)
        return cls(
            memory_bank=data["memory_bank"],
            dist_low=float(data["dist_low"]),
            dist_high=float(data["dist_high"]),
        )

    def score_and_heatmap(
        self,
        image: Image.Image,
        frame_id: str,
        heatmaps_dir: Path = HEATMAPS_DIR,
    ) -> tuple[float, str]:
        """Compute 0-1 anomaly score and save a PNG heatmap overlay."""
        patches, (h, w) = self.extractor.extract_patches(image)
        # Cosine distance on unit-normalized vectors: sqrt(max(0, 2 - 2 * dot))
        sim = patches @ self.memory_bank.T
        max_sim = np.max(sim, axis=1)
        dists = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * max_sim))

        raw_score = float(np.max(dists))
        span = max(self.dist_high - self.dist_low, 1e-6)
        anomaly_score = round(float(np.clip((raw_score - self.dist_low) / span, 0.0, 1.0)), 4)

        patch_map = dists.reshape(h, w)
        norm_map = np.clip((patch_map - self.dist_low) / span, 0.0, 1.0)

        rgb = image.convert("RGB")
        heat_resized = np.array(
            Image.fromarray((norm_map * 255).astype(np.uint8)).resize(
                rgb.size, resample=Image.BILINEAR
            )
        ) / 255.0
        colored = (cm.jet(heat_resized)[:, :, :3] * 255).astype(np.uint8)
        base_arr = np.array(rgb, dtype=np.float32)
        overlay = np.clip(0.6 * base_arr + 0.4 * colored.astype(np.float32), 0, 255).astype(
            np.uint8
        )

        heatmaps_dir.mkdir(parents=True, exist_ok=True)
        out_path = heatmaps_dir / f"{frame_id}.png"
        Image.fromarray(overlay).save(out_path, format="PNG")
        return anomaly_score, f"/vision/static/heatmaps/{frame_id}.png"
