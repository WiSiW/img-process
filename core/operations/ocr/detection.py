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
        binary_image: Binary image (text is black=255, background is white=0)

    Returns:
        Array of row sums
    """
    # Invert so text pixels are 255
    print(binary_image)
    inverted = 0 - binary_image
    return np.sum(inverted, axis=1)


def vertical_projection(binary_image: np.ndarray) -> np.ndarray:
    """Calculate vertical projection (sum of pixels along columns).

    Args:
        binary_image: Binary image (text is black=0, background is white=255)

    Returns:
        Array of column sums
    """
    # Invert so text pixels are 255
    inverted = 0 - binary_image
    return np.sum(inverted, axis=0)


def smooth_projection(projection: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Smooth projection to reduce noise.

    Args:
        projection: Input projection array
        window_size: Smoothing window size

    Returns:
        Smoothed projection
    """
    if window_size < 2:
        return projection
    kernel = np.ones(window_size) / window_size
    return np.convolve(projection, kernel, mode='same')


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


def detect_characters_by_projection(image: np.ndarray,
                                    min_line_height: int = 10,
                                    min_char_width: int = 5,
                                    line_threshold: float = 0.05,
                                    char_threshold: float = 0.05,
                                    char_gap: int = 3) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], str]:
    """Detect individual characters using horizontal then vertical projection.

    Method:
    1. First use HORIZONTAL projection to find text lines (row sums)
    2. For each line, use VERTICAL projection to find individual characters (column sums within line)

    Args:
        image: Input image
        min_line_height: Minimum text line height
        min_char_width: Minimum character width
        line_threshold: Threshold factor for line detection
        char_threshold: Threshold factor for character detection
        char_gap: Minimum gap between characters

    Returns:
        (result_image_with_boxes, list_of_bounding_boxes, description)
        Each bounding box is (x, y, width, height)
    """
    gray = ensure_gray(image)

    # Binarize image - text becomes white (255)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Step 1: Use HORIZONTAL projection to find text lines (row sums)
    # Horizontal projection: sum along columns (axis=1) gives projection along rows
    h_proj = horizontal_projection(binary)
    lines = find_text_lines_from_projection_h(h_proj, min_line_height, line_threshold)

    # Step 2: For each line, use VERTICAL projection to find characters
    all_characters = []
    result_image = image.copy()

    # Draw horizontal line boxes (green rectangles for each detected line)
    img_width = image.shape[1]
    for line_start, line_end in lines:
        # Draw green horizontal line box
        cv2.rectangle(result_image, (0, line_start), (img_width, line_end), (0, 255, 0), 2)

    for line_start, line_end in lines:
        # Extract line region (rows from line_start to line_end)
        line_binary = binary[line_start:line_end, :]

        # Get vertical projection for this line (sum along rows = column sums)
        # This gives us character positions within the line
        v_proj = vertical_projection(line_binary)

        # Find character regions in this line
        char_regions = find_character_regions_from_projection_v(
            v_proj, min_char_width, char_threshold, char_gap
        )

        # Create bounding boxes for characters in this line
        for char_start, char_end in char_regions:
            # Check actual content within the character region
            region = line_binary[:, char_start:char_end]

            # Find actual top and bottom of text in this character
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

            # Add small padding
            padding = 1
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image.shape[1] - x, w + 2 * padding)
            h = min(image.shape[0] - y, h + 2 * padding)

            all_characters.append((x, y, w, h))

    # Draw bounding boxes on result image (green boxes)
    for (x, y, w, h) in all_characters:
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    description = f"Characters detected: {len(all_characters)} in {len(lines)} lines"
    return result_image, all_characters, description


def find_text_lines_from_projection(v_projection: np.ndarray,
                                    min_line_height: int = 10,
                                    threshold_factor: float = 0.05) -> List[Tuple[int, int]]:
    """Find text line regions from vertical projection.

    Uses vertical projection (sum along rows) to find horizontal line positions.

    Args:
        v_projection: Vertical projection array (column sums)
        min_line_height: Minimum line height in pixels
        threshold_factor: Factor of max projection to use as threshold

    Returns:
        List of (start_col, end_col) tuples for each text line (horizontal bands)
    """
    # Smooth the projection to reduce noise
    smoothed = smooth_projection(v_projection, window_size=3)

    # Normalize projection
    max_proj = np.max(smoothed)
    if max_proj == 0:
        return []

    threshold = max_proj * threshold_factor

    # Find text lines (regions above threshold)
    lines = []
    in_line = False
    line_start = 0

    for i, val in enumerate(smoothed):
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
    if in_line and len(smoothed) - line_start >= min_line_height:
        lines.append((line_start, len(smoothed)))

    return lines


def find_character_regions_from_projection(h_projection: np.ndarray,
                                            min_char_width: int = 5,
                                            threshold_factor: float = 0.05,
                                            char_gap: int = 3) -> List[Tuple[int, int]]:
    """Find character regions from horizontal projection.

    Uses horizontal projection (sum along columns within a line) to find characters.

    Args:
        h_projection: Horizontal projection array (row sums within line)
        min_char_width: Minimum character width in pixels
        threshold_factor: Factor of max projection to use as threshold
        char_gap: Minimum gap between characters

    Returns:
        List of (start_row, end_row) tuples for each character
    """
    # Smooth projection
    smoothed = smooth_projection(h_projection, window_size=3)

    # Normalize projection
    max_proj = np.max(smoothed)
    if max_proj == 0:
        return []

    threshold = max_proj * threshold_factor

    # Find character regions (regions above threshold)
    chars = []
    in_char = False
    char_start = 0

    for i, val in enumerate(smoothed):
        if val > threshold and not in_char:
            # Start of character
            in_char = True
            char_start = i
        elif val <= threshold and in_char:
            # End of character
            in_char = False
            gap_size = i - char_start
            if gap_size >= min_char_width:
                chars.append((char_start, i))

    # Handle case where line ends with a character
    if in_char and len(smoothed) - char_start >= min_char_width:
        chars.append((char_start, len(smoothed)))

    # Merge nearby characters if gap is small
    if len(chars) > 1:
        merged = [chars[0]]
        for current in chars[1:]:
            last = merged[-1]
            if current[0] - last[1] <= char_gap:
                # Merge with previous
                merged[-1] = (last[0], current[1])
            else:
                merged.append(current)
        chars = merged

    return chars


def find_text_lines_from_projection_h(h_projection: np.ndarray,
                                        min_line_height: int = 10,
                                        threshold_factor: float = 0.05) -> List[Tuple[int, int]]:
    """Find text line regions from horizontal projection (row sums).

    Uses horizontal projection (sum along columns = row sums) to find horizontal line positions.

    Args:
        h_projection: Horizontal projection array (row sums)
        min_line_height: Minimum line height in pixels
        threshold_factor: Factor of max projection to use as threshold

    Returns:
        List of (start_row, end_row) tuples for each text line
    """
    # Smooth the projection to reduce noise
    smoothed = smooth_projection(h_projection, window_size=3)

    # Normalize projection
    max_proj = np.max(smoothed)
    if max_proj == 0:
        return []

    threshold = max_proj * threshold_factor

    # Find text lines (regions above threshold)
    lines = []
    in_line = False
    line_start = 0

    for i, val in enumerate(smoothed):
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
    if in_line and len(smoothed) - line_start >= min_line_height:
        lines.append((line_start, len(smoothed)))

    return lines


def find_character_regions_from_projection_v(v_projection: np.ndarray,
                                                min_char_width: int = 5,
                                                threshold_factor: float = 0.05,
                                                char_gap: int = 3) -> List[Tuple[int, int]]:
    """Find character regions from vertical projection (column sums).

    Uses vertical projection (sum along rows = column sums) to find characters.

    Args:
        v_projection: Vertical projection array (column sums)
        min_char_width: Minimum character width in pixels
        threshold_factor: Factor of max projection to use as threshold
        
        char_gap: Minimum gap between characters

    Returns:
        List of (start_col, end_col) tuples for each character
    """
    # Smooth projection
    smoothed = smooth_projection(v_projection, window_size=3)

    # Normalize projection
    max_proj = np.max(smoothed)
    if max_proj == 0:
        return []

    threshold = max_proj * threshold_factor

    # Find character regions (regions above threshold)
    chars = []
    in_char = False
    char_start = 0

    for i, val in enumerate(smoothed):
        if val > threshold and not in_char:
            # Start of character
            in_char = True
            char_start = i
        elif val <= threshold and in_char:
            # End of character
            in_char = False
            gap_size = i - char_start
            if gap_size >= min_char_width:
                chars.append((char_start, i))

    # Handle case where line ends with a character
    if in_char and len(smoothed) - char_start >= min_char_width:
        chars.append((char_start, len(smoothed)))

    # Merge nearby characters if gap is small
    if len(chars) > 1:
        merged = [chars[0]]
        for current in chars[1:]:
            last = merged[-1]
            if current[0] - last[1] <= char_gap:
                # Merge with previous
                merged[-1] = (last[0], current[1])
            else:
                merged.append(current)
        chars = merged

    return chars


def detect_table_lines(image: np.ndarray,
                       v_peak_threshold: float = 80.0,
                       h_peak_threshold: float = 80.0,
                       gap_threshold: int = 15,
                       min_line_width: int = 2,
                       min_line_height: int = 2) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[bool], List[bool], np.ndarray, str]:
    """Detect table grid lines using vertical and horizontal projections.

    Detection flow:
    1. Detect all horizontal lines
    2. Identify top and bottom outer borders by analyzing regions between lines
    3. Detect vertical lines within the horizontal border region
    4. Identify left and right outer borders by analyzing regions between vertical lines

    Args:
        image: Input image (BGR or grayscale)
        v_peak_threshold: Threshold percentage for vertical lines (0-100)
        h_peak_threshold: Threshold percentage for horizontal lines (0-100)
        gap_threshold: Maximum gap to merge continuous lines (pixels)
        min_line_width: Minimum width for vertical lines
        min_line_height: Minimum height for horizontal lines

    Returns:
        (vertical_lines, horizontal_lines, v_outer_flags, h_outer_flags, result_image, description)
        vertical_lines: List of (start_x, end_x) tuples for vertical lines
        horizontal_lines: List of (start_y, end_y) tuples for horizontal lines
        v_outer_flags: List of bool indicating if each vertical line is an outer border
        h_outer_flags: List of bool indicating if each horizontal line is an outer border
        result_image: Image with detected lines drawn
        description: Description of detection results
    """
    # Convert to grayscale and binarize
    gray = ensure_gray(image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    img_height, img_width = image.shape[:2]

    def detect_lines_1d_projection(projection: np.ndarray,
                                   threshold_pct: float,
                                   min_line_size: int,
                                   gap_threshold: int) -> List[Tuple[int, int]]:
        """Detect lines from 1D projection profile.

        Args:
            projection: 1D array of projection values
            threshold_pct: Threshold as percentage of max (0-100)
            min_line_size: Minimum line size in pixels
            gap_threshold: Maximum gap to merge adjacent lines

        Returns:
            List of (start, end) tuples for detected lines
        """
        max_val = np.max(projection)
        if max_val == 0:
            return []

        threshold = max_val * (threshold_pct / 100.0)

        lines = []
        in_line = False
        start_idx = 0

        for i, val in enumerate(projection):
            if val >= threshold and not in_line:
                in_line = True
                start_idx = i
            elif val < threshold and in_line:
                in_line = False
                if i - start_idx >= min_line_size:
                    lines.append((start_idx, i))

        if in_line and len(projection) - start_idx >= min_line_size:
            lines.append((start_idx, len(projection)))

        # Merge continuous lines
        if not lines:
            return []

        merged = []
        cur_start, cur_end = lines[0]
        for i in range(1, len(lines)):
            nxt_start, nxt_end = lines[i]
            if nxt_start - cur_end <= gap_threshold:
                cur_end = nxt_end
            else:
                merged.append((cur_start, cur_end))
                cur_start, cur_end = nxt_start, nxt_end
        merged.append((cur_start, cur_end))

        return merged

    def find_peaks_in_projection(projection: np.ndarray,
                                   min_peak_height: float = 0.25,
                                   min_peak_width: int = 2) -> List[Tuple[int, int]]:
        """Find peaks in projection profile.

        Args:
            projection: 1D projection array
            min_peak_height: Minimum height as fraction of max (0-1)
            min_peak_width: Minimum width of peak in pixels

        Returns:
            List of (start, end) tuples for each peak
        """
        if len(projection) == 0 or np.max(projection) == 0:
            return []

        max_val = np.max(projection)
        threshold = max_val * min_peak_height

        peaks = []
        in_peak = False
        peak_start = 0

        for i, val in enumerate(projection):
            if val >= threshold and not in_peak:
                in_peak = True
                peak_start = i
            elif val < threshold and in_peak:
                in_peak = False
                if i - peak_start >= min_peak_width:
                    peaks.append((peak_start, i))

        if in_peak and len(projection) - peak_start >= min_peak_width:
            peaks.append((peak_start, len(projection)))

        return peaks

    def has_table_inner_lines(region_binary: np.ndarray,
                                projection_axis: int = 0,
                                min_lines_count: int = 3,
                                min_peak_height: float = 0.3,
                                debug_info: str = "") -> bool:
        """Check if a region contains table-style inner lines (multiple evenly spaced lines).

        Table inner lines should be:
        1. Multiple lines (at least min_lines_count)
        2. Roughly evenly spaced
        3. Strong horizontal/vertical projections

        Args:
            region_binary: Binary image region
            projection_axis: 0 for horizontal lines, 1 for vertical lines
            min_lines_count: Minimum number of lines to consider as table
            min_peak_height: Minimum peak height as fraction of max
            debug_info: Debug info string for logging

        Returns:
            True if table-style inner lines are detected in the region
        """
        if region_binary.size == 0:
            if debug_info:
                print(f"  [DEBUG] {debug_info}: Region is empty")
            return False

        # Calculate projection
        proj = np.sum(region_binary, axis=projection_axis)

        if len(proj) == 0 or np.max(proj) == 0:
            if debug_info:
                print(f"  [DEBUG] {debug_info}: Projection is empty or zero")
            return False

        max_val = np.max(proj)
        threshold = max_val * min_peak_height

        # Find peaks
        peaks = find_peaks_in_projection(proj, min_peak_height, 2)

        if debug_info:
            print(f"  [DEBUG] {debug_info}:")
            print(f"    Region shape: {region_binary.shape}")
            print(f"    Projection: max={max_val:.1f}, threshold={threshold:.1f} ({min_peak_height*100:.0f}%)")
            print(f"    Peaks found: {len(peaks)}")
            for idx, (s, e) in enumerate(peaks[:5]):
                print(f"      Peak {idx}: {s}-{e} (width={e-s}, max={np.max(proj[s:e]):.1f})")
            if len(peaks) > 5:
                print(f"      ... and {len(peaks)-5} more")

        # Check if we have enough lines for a table
        if len(peaks) < min_lines_count:
            if debug_info:
                print(f"    -> Not enough peaks ({len(peaks)} < {min_lines_count}), not a table region")
            return False

        # Check if peaks are roughly evenly spaced (table feature)
        if len(peaks) >= 2:
            peak_centers = [(s + e) // 2 for s, e in peaks]
            spacings = [peak_centers[i+1] - peak_centers[i] for i in range(len(peak_centers)-1)]
            if len(spacings) > 1:
                avg_spacing = np.mean(spacings)
                spacing_variance = np.std(spacings) / avg_spacing if avg_spacing > 0 else float('inf')
                if debug_info:
                    print(f"    Peak spacings: {spacings}, avg={avg_spacing:.1f}, variance={spacing_variance:.2f}")
                # Table lines should have relatively consistent spacing
                if spacing_variance < 0.3:  # Less than 30% variation
                    if debug_info:
                        print(f"    -> Consistent spacing detected, this is a TABLE region")
                    return True
                else:
                    if debug_info:
                        print(f"    -> Spacing not consistent ({spacing_variance:.2f} > 0.3), not a table")
                    return False

        if debug_info:
            print(f"    -> Multiple peaks found, considering as table region")
        return len(peaks) >= min_lines_count

    def find_horizontal_outer_borders(lines: List[Tuple[int, int]]) -> Tuple[int, int]:
        """Find top and bottom outer borders from horizontal lines.

        Strategy: Find the largest group of evenly-spaced lines (table rows).
        The first line of this group is the top border, last line is bottom border.
        Exclude outlier spacings (e.g., title regions) that are much larger than typical.

        Args:
            lines: List of (start_y, end_y) tuples

        Returns:
            (top_border_idx, bottom_border_idx)
        """
        print("\n" + "="*60)
        print("FINDING HORIZONTAL OUTER BORDERS")
        print("="*60)

        if len(lines) == 0:
            print("  No lines detected!")
            return -1, -1
        if len(lines) == 1:
            print("  Only 1 line, returning (0, 0)")
            return 0, 0

        print(f"\n  Total horizontal lines: {len(lines)}")
        for idx, (s, e) in enumerate(lines):
            print(f"    Line {idx}: y={s} to y={e} (center={(s+e)//2})")

        # Calculate spacing between consecutive lines
        spacings = []
        for i in range(len(lines) - 1):
            current_center = (lines[i][0] + lines[i][1]) // 2
            next_center = (lines[i+1][0] + lines[i+1][1]) // 2
            spacing = next_center - current_center
            spacings.append(spacing)

        print(f"\n  Spacings between lines: {spacings}")

        # Find the largest group of evenly-spaced lines (table)
        min_table_lines = 4  # At least 4 lines for a table

        if len(lines) < min_table_lines:
            print(f"  Not enough lines for table detection, returning first and last")
            return 0, len(lines) - 1

        # Identify typical spacing by finding the median and filtering outliers
        median_spacing = np.median(spacings)
        print(f"  Median spacing: {median_spacing:.1f}")

        # Mark spacings that are significantly larger than median (outliers)
        outlier_threshold = median_spacing * 2.0  # Spacing 2x larger than median is outlier
        is_outlier = [s > outlier_threshold for s in spacings]
        print(f"  Outlier threshold (>2x median): {outlier_threshold:.1f}")
        print(f"  Outlier spacings: {[i for i, o in enumerate(is_outlier) if o]}")

        # Find the largest cluster of similar spacings (non-outliers)
        best_start = 0
        best_end = len(lines) - 1
        best_cv = float('inf')

        print(f"\n  Searching for table region (min {min_table_lines} lines, CV < 0.15, no outliers)...")

        # Find valid starting positions (after outliers)
        valid_starts = []
        for i in range(len(lines) - min_table_lines + 1):
            # A valid start is either:
            # 1. Position 0 (start of list)
            # 2. Position after an outlier spacing
            if i == 0:
                valid_starts.append(i)
            elif is_outlier[i - 1]:
                valid_starts.append(i)
                print(f"    Valid start position: {i} (after outlier at spacing {i-1})")

        print(f"    Valid start positions: {valid_starts}")

        for start in valid_starts:
            print(f"\n    Trying start={start}:")
            for end in range(start + min_table_lines - 1, len(lines)):
                # Check if any spacing in this range is an outlier
                range_outliers = is_outlier[start:end]
                if any(range_outliers):
                    # This range contains outlier spacing, skip to next start
                    first_outlier = range_outliers.index(True) + start
                    print(f"      end={end}: SKIP - contains outlier at spacing {first_outlier}")
                    break  # Break inner loop, try next start position

                subset_spacings = spacings[start:end]
                if len(subset_spacings) < 2:
                    continue

                subset_mean = np.mean(subset_spacings)
                subset_std = np.std(subset_spacings)
                cv = subset_std / subset_mean if subset_mean > 0 else float('inf')

                line_count = end - start + 1

                print(f"      end={end}: {line_count} lines, CV={cv:.3f}")

                # Check if this is a good table region (low coefficient of variation)
                if cv < 0.15:
                    # Prefer longer sequences
                    if line_count > (best_end - best_start + 1) or \
                       (line_count == (best_end - best_start + 1) and cv < best_cv):
                        best_start = start
                        best_end = end
                        best_cv = cv
                        print(f"        *** NEW BEST: lines {start}-{end}")

        top_idx = best_start
        bottom_idx = best_end

        print(f"\n  RESULT: Top border = Line {top_idx}, Bottom border = Line {bottom_idx}")
        print(f"          Table has {best_end - best_start + 1} lines with consistent spacing")
        print("="*60)

        return top_idx, bottom_idx

    def find_vertical_outer_borders(lines: List[Tuple[int, int]],
                                     table_top: int,
                                     table_bottom: int) -> Tuple[int, int]:
        """Find left and right outer borders from vertical lines.

        Strategy: Find the largest group of evenly-spaced vertical lines (table columns).
        The first line of this group is the left border, last line is right border.

        Args:
            lines: List of (start_x, end_x) tuples
            table_top: Y coordinate of table top border
            table_bottom: Y coordinate of table bottom border

        Returns:
            (left_border_idx, right_border_idx)
        """
        print("\n" + "="*60)
        print("FINDING VERTICAL OUTER BORDERS")
        print("="*60)
        print(f"  Table vertical range: y={table_top} to y={table_bottom}")

        if len(lines) == 0:
            print("  No vertical lines detected!")
            return -1, -1
        if len(lines) == 1:
            print("  Only 1 vertical line, returning (0, 0)")
            return 0, 0

        # Filter lines to only those within table vertical region
        valid_lines = []
        valid_indices = []
        print(f"\n  Total vertical lines: {len(lines)}")
        for idx, (start_x, end_x) in enumerate(lines):
            line_center_x = (start_x + end_x) // 2
            col = binary[:, max(0, min(line_center_x, img_width - 1))]
            table_region = col[table_top:table_bottom]
            coverage = np.sum(table_region > 0) / len(table_region) if len(table_region) > 0 else 0
            is_valid = coverage > 0.3
            print(f"    Line {idx}: x={start_x}-{end_x} (center={line_center_x}, coverage={coverage:.2%}) {'VALID' if is_valid else 'filtered'}")
            if is_valid:
                valid_lines.append((start_x, end_x))
                valid_indices.append(idx)

        if len(valid_lines) == 0:
            print("  No valid lines in table region, returning first and last")
            return 0, len(lines) - 1
        if len(valid_lines) == 1:
            print("  Only 1 valid line, returning it as both borders")
            return valid_indices[0], valid_indices[0]

        print(f"\n  Valid lines for border detection: {len(valid_lines)}")

        # Calculate spacing between consecutive valid lines
        spacings = []
        for i in range(len(valid_lines) - 1):
            current_center = (valid_lines[i][0] + valid_lines[i][1]) // 2
            next_center = (valid_lines[i+1][0] + valid_lines[i+1][1]) // 2
            spacing = next_center - current_center
            spacings.append(spacing)

        print(f"  Spacings between valid lines: {spacings}")

        # Find the largest cluster of similar spacings
        min_table_cols = 3  # At least 3 columns for a table
        best_start = 0
        best_end = len(valid_lines) - 1
        best_cv = float('inf')

        print(f"\n  Searching for table columns (min {min_table_cols} lines, CV < 0.15)...")

        for start in range(len(valid_lines) - min_table_cols + 1):
            for end in range(start + min_table_cols - 1, len(valid_lines)):
                subset_spacings = spacings[start:end]
                if len(subset_spacings) < 2:
                    continue

                subset_mean = np.mean(subset_spacings)
                subset_std = np.std(subset_spacings)
                cv = subset_std / subset_mean if subset_mean > 0 else float('inf')

                col_count = end - start + 1

                if cv < 0.15:
                    if col_count > (best_end - best_start + 1) or \
                       (col_count == (best_end - best_start + 1) and cv < best_cv):
                        best_start = start
                        best_end = end
                        best_cv = cv
                        print(f"    Found candidate: valid lines {start}-{end}, {col_count} cols, CV={cv:.3f}")

        result = (valid_indices[best_start], valid_indices[best_end])
        print(f"\n  RESULT: Left border = Line {result[0]}, Right border = Line {result[1]}")
        print(f"          Table has {best_end - best_start + 1} columns with consistent spacing")
        print("="*60)

        return result

    print("\n\n" + "="*60)
    print("TABLE DETECTION START")
    print(f"Image size: {img_width}x{img_height}")
    print("="*60)

    # ========== STEP 1: Detect Horizontal Lines ==========
    print("\n" + "="*60)
    print("STEP 1: Detecting Horizontal Lines")
    print("="*60)
    h_proj = np.sum(binary, axis=1)
    print(f"  Horizontal projection: max={np.max(h_proj):.1f}, threshold={h_peak_threshold}%")
    h_lines = detect_lines_1d_projection(h_proj, h_peak_threshold, min_line_height, gap_threshold)
    print(f"  Detected {len(h_lines)} horizontal lines")

    # ========== STEP 2: Determine Top and Bottom Outer Borders ==========
    print("\n" + "="*60)
    print("STEP 2: Finding Horizontal Outer Borders")
    print("="*60)
    if len(h_lines) >= 2:
        top_border_idx, bottom_border_idx = find_horizontal_outer_borders(h_lines)
    elif len(h_lines) == 1:
        top_border_idx = bottom_border_idx = 0
    else:
        top_border_idx = bottom_border_idx = -1

    h_outer_flags = [i == top_border_idx or i == bottom_border_idx
                     for i in range(len(h_lines))]

    # Get table vertical boundaries
    table_top = h_lines[top_border_idx][0] if top_border_idx >= 0 else 0
    table_bottom = h_lines[bottom_border_idx][1] if bottom_border_idx >= 0 else img_height

    print("\n" + "="*60)
    print("STEP 1-2 SUMMARY: Horizontal Lines Detection")
    print("="*60)
    print(f"  Detected {len(h_lines)} horizontal lines")
    for i, (s, e) in enumerate(h_lines):
        flag = "OUTER" if h_outer_flags[i] else "inner"
        print(f"    H{i}: y={s}-{e} [{flag}]")
    print(f"  Table vertical boundaries: y={table_top} to y={table_bottom}")

    # ========== STEP 3: Detect Vertical Lines in Each Row ==========
    print("\n" + "="*60)
    print("STEP 3: Detecting Vertical Lines in Each Row")
    print("="*60)

    # For each row (between horizontal lines), detect vertical lines
    row_vertical_lines = []  # List of lists: vertical lines for each row

    for i in range(len(h_lines) - 1):
        row_top = h_lines[i][1]      # end of current horizontal line
        row_bottom = h_lines[i+1][0]  # start of next horizontal line
        row_height = row_bottom - row_top

        if row_height < 10:  # Skip very small rows
            continue

        # Extract this row's region
        row_binary = binary[row_top:row_bottom, :]
        v_proj = np.sum(row_binary, axis=0)
        v_lines_in_row = detect_lines_1d_projection(v_proj, v_peak_threshold, min_line_width, gap_threshold)

        row_vertical_lines.append({
            'row_idx': i,
            'top': row_top,
            'bottom': row_bottom,
            'v_lines': v_lines_in_row
        })

        print(f"  Row {i} (y={row_top}-{row_bottom}): {len(v_lines_in_row)} vertical lines")
        for j, (sx, ex) in enumerate(v_lines_in_row):
            print(f"    V{i}.{j}: x={sx}-{ex}")

    # ========== STEP 4: Determine Left and Right Outer Borders ==========
    print("\n" + "="*60)
    print("STEP 4: Finding Vertical Outer Borders")
    print("="*60)

    # Collect all vertical line positions
    all_v_line_positions = []
    for row_data in row_vertical_lines:
        for (sx, ex) in row_data['v_lines']:
            center_x = (sx + ex) // 2
            all_v_line_positions.append(center_x)

    if len(all_v_line_positions) == 0:
        print("  No vertical lines detected in any row!")
        left_border_x = table_top
        right_border_x = table_bottom
    else:
        # Cluster vertical lines to find consistent positions
        from collections import defaultdict
        position_clusters = defaultdict(list)

        # Simple clustering: group lines within 20 pixels
        tolerance = 20
        sorted_positions = sorted(set(all_v_line_positions))

        clusters = []
        current_cluster = [sorted_positions[0]] if sorted_positions else []

        for pos in sorted_positions[1:]:
            if pos - current_cluster[-1] <= tolerance:
                current_cluster.append(pos)
            else:
                clusters.append(current_cluster)
                current_cluster = [pos]
        if current_cluster:
            clusters.append(current_cluster)

        print(f"  Found {len(clusters)} vertical line clusters")
        for i, cluster in enumerate(clusters):
            avg_x = int(np.mean(cluster))
            print(f"    Cluster {i}: avg_x={avg_x}, count={len(cluster)}")

        # The clusters with most occurrences are likely the table columns
        clusters.sort(key=lambda c: len(c), reverse=True)

        if len(clusters) >= 2:
            # Sort by position to get leftmost and rightmost
            clusters_by_pos = sorted(clusters, key=lambda c: np.mean(c))
            left_border_x = int(np.mean(clusters_by_pos[0]))
            right_border_x = int(np.mean(clusters_by_pos[-1]))
            print(f"  Left border: x={left_border_x} (cluster size {len(clusters_by_pos[0])})")
            print(f"  Right border: x={right_border_x} (cluster size {len(clusters_by_pos[-1])})")
        elif len(clusters) == 1:
            left_border_x = right_border_x = int(np.mean(clusters[0]))
        else:
            left_border_x = right_border_x = img_width // 2

    print("\n" + "="*60)
    print("STEP 3-4 SUMMARY: Vertical Lines Detection")
    print("="*60)
    print(f"  Total rows analyzed: {len(row_vertical_lines)}")
    print(f"  Left border: x={left_border_x}")
    print(f"  Right border: x={right_border_x}")

    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"  Horizontal lines: {len(h_lines)} (outer: {h_outer_flags.count(True)})")
    print(f"  Vertical line clusters: {len(clusters) if 'clusters' in locals() else 0}")
    print(f"  Table region: ({left_border_x}, {table_top}) to ({right_border_x}, {table_bottom})")

    # ========== Draw Table Grid ==========
    result_image = image.copy()

    red_color = (0, 0, 255)      # Outer borders - red
    orange_color = (0, 165, 255)  # Inner lines - orange

    # Draw vertical lines detected in each row (inner lines - orange)
    for row_data in row_vertical_lines:
        row_top = row_data['top']
        row_bottom = row_data['bottom']
        for j, (sx, ex) in enumerate(row_data['v_lines']):
            line_x = (sx + ex) // 2
            # Only draw if it's not the outer border
            if abs(line_x - left_border_x) > 20 and abs(line_x - right_border_x) > 20:
                cv2.line(result_image, (line_x, row_top), (line_x, row_bottom), orange_color, 2)

    # Draw outer vertical borders (red) - across entire table
    cv2.line(result_image, (left_border_x, table_top), (left_border_x, table_bottom), red_color, 3)
    cv2.putText(result_image, "L", (left_border_x + 5, table_top + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, red_color, 2)
    cv2.line(result_image, (right_border_x, table_top), (right_border_x, table_bottom), red_color, 3)
    cv2.putText(result_image, "R", (right_border_x + 5, table_top + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, red_color, 2)

    # Draw horizontal lines
    for idx, (start_y, end_y) in enumerate(h_lines):
        line_y = (start_y + end_y) // 2
        is_outer = h_outer_flags[idx]
        color = red_color if is_outer else orange_color
        label = f"H{idx+1}"

        # Draw horizontal line across the table width
        cv2.line(result_image, (left_border_x, line_y), (right_border_x, line_y), color, 2)
        cv2.putText(result_image, label, (left_border_x + 5, line_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Prepare return values (convert row-based vertical lines to old format for compatibility)
    all_v_lines = []
    for row_data in row_vertical_lines:
        all_v_lines.extend(row_data['v_lines'])

    description = f"Table grid: {len(clusters) if 'clusters' in locals() else 0} vertical clusters, {len(h_lines)} horizontal lines"
    return all_v_lines, h_lines, [], h_outer_flags, result_image, description
