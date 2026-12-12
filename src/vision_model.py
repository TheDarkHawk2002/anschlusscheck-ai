"""Real PyTorch Dual-Branch Multi-Task CNN (DocVisionNet) for German utility documents.

Branch 1 (Global 96x96 RGB): Classifies full page into 4 document types:
  0 = antragsformular, 1 = lageplan, 2 = datenblatt, 3 = ungueltig
Branch 2 (Signature ROI - bottom 26% resized to 48x96 RGB):
  Detects presence of handwritten signature / installer stamp on form pages.

Designed for fast On-Premise CPU inference (< 15 ms per page, zero cloud dependency).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .synth_docs import CLASSES, CLASS_LABELS_DE

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "doc_vision_net.pt"


def preprocess_page_tensors(img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """Converts a PIL page image into (global_tensor [3,96,96], sig_roi_tensor [3,48,96])."""
    rgb = img.convert("RGB")
    w, h = rgb.size

    # Global view (96x96)
    g_img = rgb.resize((96, 96), Image.BILINEAR)
    g_arr = np.asarray(g_img, dtype=np.float32).transpose(2, 0, 1) / 255.0

    # Dedicated bottom signature zone (last 28% of page height)
    crop_top = int(h * 0.72)
    roi = rgb.crop((0, crop_top, w, h)).resize((96, 48), Image.BILINEAR)
    r_arr = np.asarray(roi, dtype=np.float32).transpose(2, 0, 1) / 255.0

    return torch.from_numpy(g_arr), torch.from_numpy(r_arr)


class DocVisionNet(nn.Module):
    """Lightweight dual-branch PyTorch CNN (~115k params) for On-Premise CPU document inspection."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.page_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 48x48
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 24x24
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),  # preserves top/mid/bottom structure!
        )
        self.doc_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(96, num_classes),
        )

        # Dedicated signature/stamp ROI CNN (input 3x48x96)
        self.sig_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 24x48
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 12x24
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.sig_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48 * 2 * 4, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(48, 1),
        )

    def forward(self, global_x: torch.Tensor, sig_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        doc_logits = self.doc_head(self.page_encoder(global_x))
        sig_logit = self.sig_head(self.sig_encoder(sig_x)).squeeze(-1)
        return doc_logits, sig_logit


class DocVisionInference:
    """Thread-safe CPU inference wrapper around a trained DocVisionNet checkpoint."""

    def __init__(self, checkpoint_path: Path = MODEL_PATH) -> None:
        self.checkpoint_path = checkpoint_path
        self.model = DocVisionNet(num_classes=len(CLASSES))
        self.metadata: dict[str, Any] = {}
        if checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            self.model.load_state_dict(ckpt["state_dict"])
            self.metadata = ckpt.get("metadata", {})
        self.model.eval()

    @property
    def is_trained(self) -> bool:
        return self.checkpoint_path.exists()

    def predict_page(self, img: Image.Image) -> dict[str, Any]:
        t0 = time.perf_counter()
        g_t, r_t = preprocess_page_tensors(img)
        with torch.no_grad():
            doc_logits, sig_logit = self.model(g_t.unsqueeze(0), r_t.unsqueeze(0))
            probs = torch.softmax(doc_logits, dim=-1).squeeze(0).numpy()
            sig_prob = float(torch.sigmoid(sig_logit).item())
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        top_idx = int(np.argmax(probs))
        doc_type = CLASSES[top_idx]
        confidence = round(float(probs[top_idx]), 4)

        return {
            "doc_type": doc_type,
            "doc_type_label": CLASS_LABELS_DE[doc_type],
            "confidence": confidence,
            "probabilities": {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))},
            "signature_prob": round(sig_prob, 4),
            "signature_detected": sig_prob >= 0.50,
            "inference_ms": latency_ms,
        }
