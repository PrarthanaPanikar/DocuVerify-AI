"""YOLO classification service using Ultralytics on CPU."""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from ultralytics import YOLO


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClassificationResult:
    """Output from the YOLO document classification model."""

    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]


class ClassifierService:
    """Wrapper around the existing YOLO11n-cls model (CPU inference only)."""

    def __init__(self, model_path: Path):
        self.model_path = model_path
        self._model: Optional[YOLO] = None

    def load(self) -> None:
        """Load the YOLO model into memory."""
        if self._model is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO model file not found at {self.model_path}")
        logger.info("Loading YOLO classification model from %s (CPU)", self.model_path)
        self._model = YOLO(str(self.model_path))

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> Dict[int, str]:
        if self._model is None:
            return {}
        return {int(k): str(v) for k, v in self._model.names.items()}

    def classify_image(self, image: Image.Image) -> ClassificationResult:
        """Classify a single PIL Image on CPU."""
        if self._model is None:
            self.load()
        assert self._model is not None

        results = self._model.predict(source=image, device="cpu", verbose=False)
        result = results[0]
        probs = result.probs
        if probs is None:
            raise RuntimeError("YOLO model did not return classification probabilities.")

        names = self.class_names
        prob_values = probs.data.cpu().tolist()
        probabilities = {names[idx]: round(float(score), 4) for idx, score in enumerate(prob_values)}

        top_idx = int(probs.top1)
        top_conf = round(float(probs.top1conf.item()), 4)
        predicted_class = names.get(top_idx, "other")

        return ClassificationResult(
            predicted_class=predicted_class,
            confidence=top_conf,
            probabilities=probabilities,
        )

    def classify_images(self, images: List[Image.Image]) -> ClassificationResult:
        """Classify one or more document page images and select the most informative prediction."""
        if not images:
            raise ValueError("At least one image is required for classification.")

        page_results = [self.classify_image(img) for img in images]
        non_other = [res for res in page_results if res.predicted_class != "other"]
        if non_other:
            return max(non_other, key=lambda r: r.confidence)
        return max(page_results, key=lambda r: r.confidence)
