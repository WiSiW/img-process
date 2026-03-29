"""
Edge detection operations.
"""
from typing import Tuple
import cv2
import numpy as np

from translations.i18n import _, t
from .base import EdgeType


class EdgeDetection:
    """Provides edge detection operations."""

    @staticmethod
    def detect_edges(image: np.ndarray, edge_type: EdgeType,
                     threshold1: int = 100, threshold2: int = 200) -> Tuple[np.ndarray, str]:
        """Apply edge detection to the image."""
        # Convert to grayscale if needed for some edge detectors
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        if edge_type == EdgeType.CANNY:
            result = cv2.Canny(gray, threshold1, threshold2)
            # Convert back to BGR for display consistency
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            description = f"Canny edge detection (thresholds: {threshold1}, {threshold2})"
        elif edge_type == EdgeType.SOBEL:
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            result = cv2.magnitude(sobelx, sobely)
            result = np.uint8(np.clip(result, 0, 255))
            if len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            description = "Sobel edge detection"
        elif edge_type == EdgeType.LAPLACIAN:
            result = cv2.Laplacian(gray, cv2.CV_64F)
            result = np.uint8(np.absolute(result))
            if len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            description = "Laplacian edge detection"
        elif edge_type == EdgeType.SCHARR:
            scharrx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
            scharry = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
            result = cv2.magnitude(scharrx, scharry)
            result = np.uint8(np.clip(result, 0, 255))
            if len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            description = "Scharr edge detection"
        else:
            result = image.copy()
            description = "No edge detection"

        return result, description
