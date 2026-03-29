"""
Base enums and utilities for image processing operations.
"""
from enum import Enum
from typing import Tuple
import numpy as np
import cv2

from translations.i18n import _, t


class FilterType(Enum):
    """Enumeration of available filter types."""
    BLUR = "Gaussian Blur"
    MEDIAN = "Median Filter"
    BILATERAL = "Bilateral Filter"
    BOX = "Box Filter"


class EdgeType(Enum):
    """Enumeration of edge detection types."""
    CANNY = "Canny Edge"
    SOBEL = "Sobel Edge"
    LAPLACIAN = "Laplacian Edge"
    SCHARR = "Scharr Edge"


class MorphType(Enum):
    """Enumeration of morphological operations."""
    ERODE = "Erosion"
    DILATE = "Dilation"
    OPEN = "Opening"
    CLOSE = "Closing"


class ColorSpace(Enum):
    """Enumeration of color spaces."""
    GRAY = "Grayscale"
    HSV = "HSV"
    LAB = "LAB"
    YUV = "YUV"
    RGB = "RGB (Inverted)"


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


def get_image_info(image: np.ndarray) -> dict:
    """Get information about the image."""
    info = {
        "width": image.shape[1],
        "height": image.shape[0],
        "channels": image.shape[2] if len(image.shape) > 2 else 1,
        "dtype": str(image.dtype),
        "total_pixels": image.shape[0] * image.shape[1],
        "memory_size": image.nbytes
    }
    return info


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
