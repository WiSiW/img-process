"""
Base utilities and enums for OCR operations.
"""
from enum import Enum
import numpy as np
import cv2


class BinarizeMethod(Enum):
    """Enumeration of binarization methods for OCR."""
    OTSU = "otsu"
    ADAPTIVE_MEAN = "adaptive_mean"
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"
    SAUVOLA = "sauvola"


class OCREngine(Enum):
    """Enumeration of OCR engines."""
    EASYOCR = "easyocr"
    TESSERACT = "tesseract"
    PADDLE = "paddle"


def ensure_gray(image: np.ndarray) -> np.ndarray:
    """Ensure image is grayscale."""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Ensure image is BGR format."""
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def sauvola_binarization(image: np.ndarray, window_size: int = 15,
                         k: float = 0.2, r: float = 128.0) -> np.ndarray:
    """Apply Sauvola binarization."""
    try:
        from scipy.ndimage import uniform_filter
    except ImportError:
        # Fallback to adaptive threshold if scipy not available
        return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, window_size, 2)

    # Calculate local mean and standard deviation
    mean = uniform_filter(image.astype(np.float32), window_size)
    mean_sq = uniform_filter(image.astype(np.float32) ** 2, window_size)
    std = np.sqrt(mean_sq - mean ** 2)

    # Sauvola threshold
    threshold = mean * (1 + k * (std / r - 1))

    # Apply threshold
    result = np.where(image > threshold, 255, 0).astype(np.uint8)
    return result
