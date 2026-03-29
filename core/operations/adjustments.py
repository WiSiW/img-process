"""
Image adjustment operations.
"""
from typing import Tuple, Optional
import cv2
import numpy as np

from translations.i18n import _, t


class Adjustments:
    """Provides image adjustment operations."""

    @staticmethod
    def adjust_brightness_contrast(image: np.ndarray, brightness: int = 0,
                                   contrast: float = 1.0) -> Tuple[np.ndarray, str]:
        """Adjust image brightness and contrast."""
        # brightness: -100 to 100
        # contrast: 0.5 to 3.0
        result = cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
        description = f"Brightness={brightness}, Contrast={contrast:.2f}"
        return result, description

    @staticmethod
    def apply_threshold(image: np.ndarray, threshold: int = 127,
                         max_value: int = 255,
                         thresh_type: int = cv2.THRESH_BINARY) -> Tuple[np.ndarray, str]:
        """Apply thresholding to the image."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        _, result = cv2.threshold(gray, threshold, max_value, thresh_type)

        thresh_type_names = {
            cv2.THRESH_BINARY: "Binary",
            cv2.THRESH_BINARY_INV: "Binary Inverted",
            cv2.THRESH_TRUNC: "Truncate",
            cv2.THRESH_TOZERO: "To Zero",
            cv2.THRESH_TOZERO_INV: "To Zero Inverted",
            cv2.THRESH_OTSU: "Otsu",
            cv2.THRESH_TRIANGLE: "Triangle"
        }
        type_name = thresh_type_names.get(thresh_type, "Unknown")
        description = f"Threshold: {type_name} (value={threshold})"

        # Convert back to BGR for display consistency
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
        return result, description

    @staticmethod
    def rotate_image(image: np.ndarray, angle: float,
                     scale: float = 1.0) -> Tuple[np.ndarray, str]:
        """Rotate the image by a given angle."""
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)

        # Calculate new bounding box size to avoid cropping
        cos_val = abs(M[0, 0])
        sin_val = abs(M[0, 1])
        new_w = int(h * sin_val + w * cos_val)
        new_h = int(h * cos_val + w * sin_val)

        # Adjust rotation matrix to center the image
        M[0, 2] += (new_w - w) // 2
        M[1, 2] += (new_h - h) // 2

        result = cv2.warpAffine(image, M, (new_w, new_h))
        description = f"Rotate {angle}°, scale={scale:.2f}"
        return result, description

    @staticmethod
    def flip_image(image: np.ndarray, flip_code: int) -> Tuple[np.ndarray, str]:
        """Flip the image horizontally, vertically, or both."""
        result = cv2.flip(image, flip_code)
        if flip_code == 0:
            description = "Flip vertically"
        elif flip_code == 1:
            description = "Flip horizontally"
        elif flip_code == -1:
            description = "Flip both axes"
        else:
            description = "No flip"
        return result, description

    @staticmethod
    def resize_image(image: np.ndarray, width: Optional[int] = None,
                     height: Optional[int] = None,
                     interpolation: int = cv2.INTER_LINEAR) -> Tuple[np.ndarray, str]:
        """Resize the image to specified dimensions."""
        (h, w) = image.shape[:2]

        if width is None and height is None:
            return image.copy(), "No resize"

        if width is None:
            ratio = height / float(h)
            width = int(w * ratio)
        elif height is None:
            ratio = width / float(w)
            height = int(h * ratio)

        result = cv2.resize(image, (width, height), interpolation=interpolation)
        description = f"Resize to {width}x{height}"
        return result, description

    @staticmethod
    def add_noise(image: np.ndarray, noise_type: str = "gaussian",
                  intensity: float = 0.01) -> Tuple[np.ndarray, str]:
        """Add noise to the image."""
        result = image.copy().astype(np.float32) / 255.0

        if noise_type == "gaussian":
            noise = np.random.normal(0, intensity, image.shape)
            result = result + noise
        elif noise_type == "salt_pepper":
            salt = np.random.random(image.shape) < intensity / 2
            pepper = np.random.random(image.shape) < intensity / 2
            result[salt] = 1.0
            result[pepper] = 0.0

        result = np.clip(result, 0, 1)
        result = (result * 255).astype(np.uint8)
        description = f"{noise_type.capitalize()} noise (intensity={intensity})"
        return result, description
