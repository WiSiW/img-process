"""
Image processing operations using OpenCV.
"""
import cv2
import numpy as np
from typing import Tuple, Optional, Callable
from enum import Enum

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


class ImageProcessor:
    """Provides various image processing operations using OpenCV."""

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
        result = cv2.warpAffine(image, M, (w, h))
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

    @staticmethod
    def apply_cartoon_effect(image: np.ndarray) -> Tuple[np.ndarray, str]:
        """Apply cartoon/ oil painting effect."""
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
    def invert_image(image: np.ndarray) -> Tuple[np.ndarray, str]:
        """Invert image colors."""
        result = cv2.bitwise_not(image)
        return result, "Color inversion"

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

    @staticmethod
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
