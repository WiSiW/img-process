"""
Text region detection using projection profile methods.
Includes horizontal and vertical projection for accurate text region detection.
"""
from typing import Tuple, List
import cv2
import numpy as np

from .base import ensure_gray, ensure_bgr


def horizontal_projection(binary_image: np.ndarray) -> np.ndarray:
    """Calculate horizontal projection (sum of pixels along rows).

    Args:
        binary_image: Binary image (text is black=0, background is white=255)

    Returns:
        Array of row sums
    """
    # Invert so text pixels are 255
    inverted = 255 - binary_image
    return np.sum(inverted, axis=1)


def vertical_projection(binary_image: np.ndarray) -> np.ndarray:
    """Calculate vertical projection (sum of pixels along columns).

    Args:
        binary_image: Binary image (text is black=0, background is white=255)

    Returns:
        Array of column sums
    """
    # Invert so text pixels are 255
    inverted = 255 - binary_image
    return np.sum(inverted, axis=0)


def find_text_lines(h_projection: np.ndarray,
                    min_line_height: int = 10,
                    threshold_factor: float = 0.1) -> List[Tuple[int, int]]:
    """Find text line regions from horizontal projection.

    Args:
        h_projection: Horizontal projection array
        min_line_height: Minimum line height in pixels
        threshold_factor: Factor of max projection to use as threshold

    Returns:
        List of (start_row, end_row) tuples for each text line
    """
    # Normalize projection
    max_proj = np.max(h_projection)
    if max_proj == 0:
        return []

    threshold = max_proj * threshold_factor

    # Find text lines (regions above threshold)
    lines = []
    in_line = False
    line_start = 0

    for i, val in enumerate(h_projection):
        if val > threshold and not in_line:
            # Start of line
            in_line = True
            line_start = i
        elif val <= threshold and in_line:
            # End of line
            in_line = False
            if i - line_start >= min_line_height:
                lines.append((line_start, i))

    # Handle case where image ends with a line
    if in_line and len(h_projection) - line_start >= min_line_height:
        lines.append((line_start, len(h_projection)))

    return lines


def find_character_regions(v_projection: np.ndarray,
                           min_char_width: int = 5,
                           threshold_factor: float = 0.05) -> List[Tuple[int, int]]:
    """Find character/word regions from vertical projection.

    Args:
        v_projection: Vertical projection array
        min_char_width: Minimum character width in pixels
        threshold_factor: Factor of max projection to use as threshold

    Returns:
        List of (start_col, end_col) tuples for each character/word
    """
    # Normalize projection
    max_proj = np.max(v_projection)
    if max_proj == 0:
        return []

    threshold = max_proj * threshold_factor

    # Find character regions
    chars = []
    in_char = False
    char_start = 0

    for i, val in enumerate(v_projection):
        if val > threshold and not in_char:
            # Start of character
            in_char = True
            char_start = i
        elif val <= threshold and in_char:
            # End of character
            in_char = False
            if i - char_start >= min_char_width:
                chars.append((char_start, i))

    # Handle case where line ends with a character
    if in_char and len(v_projection) - char_start >= min_char_width:
        chars.append((char_start, len(v_projection)))

    return chars


def merge_nearby_regions(regions: List[Tuple[int, int]],
                         gap_threshold: int = 20) -> List[Tuple[int, int]]:
    """Merge nearby regions if gap is small.

    Args:
        regions: List of (start, end) tuples
        gap_threshold: Maximum gap to merge

    Returns:
        List of merged regions
    """
    if not regions:
        return []

    # Sort by start position
    sorted_regions = sorted(regions, key=lambda x: x[0])

    merged = [sorted_regions[0]]
    for current in sorted_regions[1:]:
        last = merged[-1]
        # If gap is small, merge
        if current[0] - last[1] <= gap_threshold:
            merged[-1] = (last[0], max(last[1], current[1]))
        else:
            merged.append(current)

    return merged


def detect_text_regions(image: np.ndarray,
                       min_line_height: int = 10,
                       min_char_width: int = 5,
                       line_threshold: float = 0.1,
                       char_threshold: float = 0.05,
                       merge_gap: int = 20) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], str]:
    """Detect text regions using horizontal and vertical projection.

    This method uses projection profiles to:
    1. Find text lines using horizontal projection
    2. For each line, find character/word regions using vertical projection
    3. Merge nearby regions and return bounding boxes

    Args:
        image: Input image
        min_line_height: Minimum text line height
        min_char_width: Minimum character width
        line_threshold: Threshold factor for line detection
        char_threshold: Threshold factor for character detection
        merge_gap: Maximum gap to merge nearby regions

    Returns:
        (result_image_with_boxes, list_of_bounding_boxes, description)
        Each bounding box is (x, y, width, height)
    """
    gray = ensure_gray(image)

    # Binarize image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Get horizontal projection to find text lines
    h_proj = horizontal_projection(binary)
    lines = find_text_lines(h_proj, min_line_height, line_threshold)

    # For each line, find character regions using vertical projection
    all_regions = []
    result_image = image.copy()

    for line_start, line_end in lines:
        # Extract line region
        line_binary = binary[line_start:line_end, :]

        # Get vertical projection for this line
        v_proj = vertical_projection(line_binary)

        # Find character/word regions
        char_regions = find_character_regions(v_proj, min_char_width, char_threshold)

        # Merge nearby characters into words
        merged_chars = merge_nearby_regions(char_regions, merge_gap)

        # Create bounding boxes for this line
        for char_start, char_end in merged_chars:
            # Calculate actual bounding box
            # Check actual content within the region
            region = line_binary[:, char_start:char_end]

            # Find actual top and bottom of text in this region
            row_sums = np.sum(region, axis=1)
            content_rows = np.where(row_sums > 0)[0]

            if len(content_rows) > 0:
                actual_top = line_start + content_rows[0]
                actual_bottom = line_start + content_rows[-1] + 1
            else:
                actual_top = line_start
                actual_bottom = line_end

            x = char_start
            y = actual_top
            w = char_end - char_start
            h = actual_bottom - actual_top

            # Add padding
            padding = 2
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image.shape[1] - x, w + 2 * padding)
            h = min(image.shape[0] - y, h + 2 * padding)

            all_regions.append((x, y, w, h))

    # Draw bounding boxes on result image
    for (x, y, w, h) in all_regions:
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    description = f"Text regions detected: {len(all_regions)} lines/zones"
    return result_image, all_regions, description


def crop_text_regions(image: np.ndarray, regions: List[Tuple[int, int, int, int]],
                     padding: int = 5) -> Tuple[List[np.ndarray], str]:
    """Crop detected text regions.

    Args:
        image: Input image
        regions: List of bounding boxes (x, y, w, h)
        padding: Padding around each region

    Returns:
        (list_of_cropped_images, description)
    """
    cropped_images = []

    for (x, y, w, h) in regions:
        # Add padding
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)

        crop = image[y1:y2, x1:x2]
        cropped_images.append(crop)

    return cropped_images, f"Cropped {len(cropped_images)} text regions"


def visualize_projections(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Visualize horizontal and vertical projections for debugging.

    Args:
        image: Input image

    Returns:
        (h_projection_visualization, v_projection_visualization)
    """
    gray = ensure_gray(image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Calculate projections
    h_proj = horizontal_projection(binary)
    v_proj = vertical_projection(binary)

    # Create visualization
    h, w = binary.shape[:2]

    # Horizontal projection visualization
    h_vis = np.zeros((h, 200), dtype=np.uint8)
    max_h = np.max(h_proj)
    if max_h > 0:
        for i, val in enumerate(h_proj):
            line_len = int((val / max_h) * 190)
            cv2.line(h_vis, (0, i), (line_len, i), 255, 1)

    # Vertical projection visualization
    v_vis = np.zeros((200, w), dtype=np.uint8)
    max_v = np.max(v_proj)
    if max_v > 0:
        for i, val in enumerate(v_proj):
            line_len = int((val / max_v) * 190)
            cv2.line(v_vis, (i, 199), (i, 199 - line_len), 255, 1)

    return h_vis, v_vis
