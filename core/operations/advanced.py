"""
Advanced image processing operations.
"""
from typing import Tuple
import cv2
import numpy as np

from translations.i18n import _, t


class AdvancedOperations:
    """Provides advanced image processing operations."""

    @staticmethod
    def blur_background(image: np.ndarray, blur_strength: int = 21) -> Tuple[np.ndarray, str]:
        """Blur the background while keeping foreground sharp (simulated with depth)."""
        # This is a simplified version - in real app would use depth estimation
        # Create a simulated depth mask (center focused)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        max_dist = np.sqrt((w/2)**2 + (h/2)**2)

        Y, X = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
        mask = dist_from_center / max_dist

        # Blur the image
        blurred = cv2.GaussianBlur(image, (blur_strength, blur_strength), 0)

        # Blend based on distance from center
        mask = mask[:, :, np.newaxis] if len(image.shape) == 3 else mask
        result = (image * (1 - mask) + blurred * mask).astype(np.uint8)

        return result, f"Background blur (strength={blur_strength})"
