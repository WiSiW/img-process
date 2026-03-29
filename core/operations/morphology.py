"""
Morphological operations.
"""
from typing import Tuple
import cv2
import numpy as np

from translations.i18n import _, t
from .base import MorphType


class Morphology:
    """Provides morphological operations."""

    @staticmethod
    def apply_morphology(image: np.ndarray, morph_type: MorphType,
                         kernel_size: int = 5, iterations: int = 1) -> Tuple[np.ndarray, str]:
        """Apply morphological operations."""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))

        if morph_type == MorphType.ERODE:
            result = cv2.erode(image, kernel, iterations=iterations)
            description = f"Erosion (kernel={kernel_size}, iterations={iterations})"
        elif morph_type == MorphType.DILATE:
            result = cv2.dilate(image, kernel, iterations=iterations)
            description = f"Dilation (kernel={kernel_size}, iterations={iterations})"
        elif morph_type == MorphType.OPEN:
            result = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=iterations)
            description = f"Opening (kernel={kernel_size}, iterations={iterations})"
        elif morph_type == MorphType.CLOSE:
            result = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=iterations)
            description = f"Closing (kernel={kernel_size}, iterations={iterations})"
        else:
            result = image.copy()
            description = "No morphological operation"

        return result, description
