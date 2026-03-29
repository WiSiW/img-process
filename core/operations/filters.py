"""
Image filtering operations.
"""
from typing import Tuple
import cv2
import numpy as np

from translations.i18n import _, t
from .base import FilterType


class Filters:
    """Provides various image filtering operations."""

    @staticmethod
    def apply_filter(image: np.ndarray, filter_type: FilterType,
                     kernel_size: int = 5) -> Tuple[np.ndarray, str]:
        """Apply various filters to the image."""
        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1

        if filter_type == FilterType.BLUR:
            result = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
            description = f"Gaussian blur (kernel={kernel_size})"
        elif filter_type == FilterType.MEDIAN:
            result = cv2.medianBlur(image, kernel_size)
            description = f"Median filter (kernel={kernel_size})"
        elif filter_type == FilterType.BILATERAL:
            result = cv2.bilateralFilter(image, kernel_size, kernel_size * 2, kernel_size * 2)
            description = f"Bilateral filter (kernel={kernel_size})"
        elif filter_type == FilterType.BOX:
            result = cv2.blur(image, (kernel_size, kernel_size))
            description = f"Box filter (kernel={kernel_size})"
        else:
            result = image.copy()
            description = "No filter applied"

        return result, description

    @staticmethod
    def apply_cartoon_effect(image: np.ndarray) -> Tuple[np.ndarray, str]:
        """Apply cartoon/oil painting effect."""
        # Apply bilateral filter to smooth colors
        color = cv2.bilateralFilter(image, 9, 250, 250)
        # Convert to grayscale and apply median blur
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 7)
        # Detect edges
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                       cv2.THRESH_BINARY, 9, 2)
        # Convert edges to 3-channel
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        # Combine color and edges
        result = cv2.bitwise_and(color, edges)
        return result, "Cartoon effect"

    @staticmethod
    def apply_sharpen(image: np.ndarray) -> Tuple[np.ndarray, str]:
        """Apply sharpening filter."""
        kernel = np.array([
            [-1, -1, -1],
            [-1,  9, -1],
            [-1, -1, -1]
        ])
        result = cv2.filter2D(image, -1, kernel)
        return result, "Sharpen filter"

    @staticmethod
    def apply_emboss(image: np.ndarray) -> Tuple[np.ndarray, str]:
        """Apply emboss effect."""
        kernel = np.array([
            [-2, -1,  0],
            [-1,  1,  1],
            [ 0,  1,  2]
        ])
        result = cv2.filter2D(image, -1, kernel)
        return result, "Emboss effect"

    @staticmethod
    def apply_histogram_equalization(image: np.ndarray) -> Tuple[np.ndarray, str]:
        """Apply histogram equalization."""
        if len(image.shape) == 3:
            # Convert to YUV and equalize the Y channel
            yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            result = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
            description = "Histogram equalization (color)"
        else:
            result = cv2.equalizeHist(image)
            description = "Histogram equalization (grayscale)"
        return result, description
