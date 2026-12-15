"""Dual YOLOv8n detector for steel surface defects and PPE compliance."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image

from shared.schemas import Detection

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFECT_MODEL_PATH = ARTIFACTS_DIR / "defect_yolov8n.pt"
PPE_MODEL_PATH = ARTIFACTS_DIR / "ppe_yolov8n.pt"
VIOLATION_LABELS = {"no_helmet", "no_vest"}


class DualDetector:
    """Runs defect and PPE YOLOv8n models and counts PPE violations."""

    def __init__(
        self,
        defect_model_path: Path = DEFECT_MODEL_PATH,
        ppe_model_path: Path = PPE_MODEL_PATH,
        conf: float = 0.25,
    ) -> None:
        from ultralytics import YOLO

        self.defect_model = YOLO(str(defect_model_path))
        self.ppe_model = YOLO(str(ppe_model_path))
        self.conf = conf

    @classmethod
    def load(
        cls,
        defect_model_path: Path = DEFECT_MODEL_PATH,
        ppe_model_path: Path = PPE_MODEL_PATH,
        conf: float = 0.25,
    ) -> Optional["DualDetector"]:
        """Load both YOLOv8n models from disk, or return None if missing."""
        if not (defect_model_path.exists() and ppe_model_path.exists()):
            return None
        return cls(defect_model_path=defect_model_path, ppe_model_path=ppe_model_path, conf=conf)

    @staticmethod
    def _extract_detections(results: list, model_names: dict[int, str]) -> list[Detection]:
        detections: list[Detection] = []
        for res in results:
            if res.boxes is None:
                continue
            boxes = res.boxes
            xyxy = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            clss = boxes.cls.cpu().tolist()
            for coords, c, cls_id in zip(xyxy, confs, clss):
                label = model_names.get(int(cls_id), str(int(cls_id)))
                detections.append(
                    Detection(
                        label=label,
                        confidence=round(float(c), 4),
                        bbox=(
                            round(float(coords[0]), 2),
                            round(float(coords[1]), 2),
                            round(float(coords[2]), 2),
                            round(float(coords[3]), 2),
                        ),
                    )
                )
        return detections

    def predict(self, image: Image.Image) -> tuple[list[Detection], int]:
        """Run defect and PPE inference on an RGB PIL image."""
        rgb = image.convert("RGB")
        defect_res = self.defect_model.predict(rgb, conf=self.conf, verbose=False)
        ppe_res = self.ppe_model.predict(rgb, conf=self.conf, verbose=False)

        defect_dets = self._extract_detections(defect_res, self.defect_model.names)
        ppe_dets = self._extract_detections(ppe_res, self.ppe_model.names)
        all_dets = defect_dets + ppe_dets
        ppe_violations = sum(1 for d in ppe_dets if d.label in VIOLATION_LABELS)
        return all_dets, ppe_violations
