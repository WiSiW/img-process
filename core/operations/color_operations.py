"""
Color space conversion operations.
"""
from typing import Tuple
import cv2
import numpy as np

from translations.i18n import _, t
from .base import ColorSpace


class ColorOperations:
    """Provides color space conversion operations."""

    @staticmethod
    def convert_color_space(image: np.ndarray, color_space: ColorSpace) -> Tuple[np.ndarray, str]:
        """Convert image to different color space."""
        if len(image.shape) == 2:
            # Already grayscale
            if color_space == ColorSpace.GRAY:
                return image.copy(), "Already grayscale"
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if color_space == ColorSpace.GRAY:
            result = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            description = "Converted to grayscale"
        elif color_space == ColorSpace.HSV:
            result = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            description = "Converted to HSV color space"
        elif color_space == ColorSpace.LAB:
            result = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            description = "Converted to LAB color space"
        elif color_space == ColorSpace.YUV:
            result = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
            description = "Converted to YUV color space"
        elif color_space == ColorSpace.RGB:
            result = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            description = "Converted to RGB color space"
        else:
            result = image.copy()
            description = "No conversion"

        return result, description

    @staticmethod
    def invert_image(image: np.ndarray) -> Tuple[np.ndarray, str]:
        """Invert image colors."""
        result = cv2.bitwise_not(image)
        return result, "Color inversion"

    @staticmethod
    def apply_sepia(image: np.ndarray) -> Tuple[np.ndarray, str]:
        """Apply sepia tone effect."""
        kernel = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189]
        ])
        result = cv2.transform(image, kernel)
        result = np.clip(result, 0, 255).astype(np.uint8)
        return result, "Sepia tone effect"
