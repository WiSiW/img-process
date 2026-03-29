"""
OCR preprocessing operations.
Includes denoising, binarization, and deskewing.
"""
from typing import Tuple
import cv2
import numpy as np

from .base import ensure_gray, ensure_bgr, BinarizeMethod, sauvola_binarization


def denoise_for_ocr(image: np.ndarray, strength: int = 10) -> Tuple[np.ndarray, str]:
    """Denoise image for better OCR results.

    Args:
        image: Input image (BGR or grayscale)
        strength: Denoising strength (1-30)

    Returns:
        (denoised_image, description)
    """
    gray = ensure_gray(image)

    # Apply non-local means denoising
    result = cv2.fastNlMeansDenoising(gray, None, strength, 7, 21)

    # Convert back to BGR for display consistency
    result = ensure_bgr(result) if len(image.shape) == 3 else result

    return result, f"OCR denoise (strength={strength})"


def binarize_for_ocr(image: np.ndarray, method: str = "otsu",
                     block_size: int = 11, c: int = 2) -> Tuple[np.ndarray, str]:
    """Binarize image for OCR using various methods.

    Args:
        image: Input image
        method: Binarization method - 'otsu', 'adaptive_mean', 'adaptive_gaussian', 'sauvola'
        block_size: Block size for adaptive methods
        c: Constant for adaptive methods

    Returns:
        (binarized_image, description)
    """
    gray = ensure_gray(image)

    if method == "otsu":
        _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        desc = "OCR binarize (Otsu)"
    elif method == "adaptive_mean":
        result = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                        cv2.THRESH_BINARY, block_size, c)
        desc = f"OCR binarize (Adaptive Mean, block={block_size})"
    elif method == "adaptive_gaussian":
        result = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, block_size, c)
        desc = f"OCR binarize (Adaptive Gaussian, block={block_size})"
    elif method == "sauvola":
        result = sauvola_binarization(gray, window_size=block_size, k=0.2)
        desc = f"OCR binarize (Sauvola, window={block_size})"
    else:
        _, result = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        desc = "OCR binarize (Global)"

    # Convert back to BGR
    result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    return result, desc


def deskew_text(image: np.ndarray) -> Tuple[np.ndarray, str]:
    """Deskew text image using projection profile.

    Args:
        image: Input image

    Returns:
        (deskewed_image, description)
    """
    gray = ensure_gray(image)

    # Threshold
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find all non-zero points
    coords = np.column_stack(np.where(binary > 0))

    if len(coords) < 10:
        return image, "Deskew (no text found)"

    # Fit line to points
    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Rotate image
    if abs(angle) > 0.5:
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        result = cv2.warpAffine(image, M, (w, h),
                                flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(255, 255, 255))
        return result, f"Deskew (angle={angle:.2f}°)"
    else:
        return image, "Deskew (no correction needed)"
