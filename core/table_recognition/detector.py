"""
Table detection using projection-based methods.

This module provides algorithms for detecting table grid lines using
vertical and horizontal projections.
"""
from typing import Tuple, List, Optional
from collections import defaultdict
import numpy as np
import cv2

from .models import TableRecognitionResult


def ensure_gray(image: np.ndarray) -> np.ndarray:
    """Ensure image is grayscale."""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def horizontal_projection(binary_image: np.ndarray) -> np.ndarray:
    """Calculate horizontal projection (sum of pixels along rows).

    Args:
        binary_image: Binary image (text is black=0, background is white=255)

    Returns:
        Array of row sums
    """
    inverted = 255 - binary_image
    return np.sum(inverted, axis=1)


def vertical_projection(binary_image: np.ndarray) -> np.ndarray:
    """Calculate vertical projection (sum of pixels along columns).

    Args:
        binary_image: Binary image (text is black=0, background is white=255)

    Returns:
        Array of column sums
    """
    inverted = 255 - binary_image
    return np.sum(inverted, axis=0)


def smooth_projection(projection: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Smooth projection to reduce noise."""
    if window_size < 2:
        return projection
    kernel = np.ones(window_size) / window_size
    return np.convolve(projection, kernel, mode='same')


def find_peaks_in_projection(projection: np.ndarray,
                               min_peak_height: float = 0.25,
                               min_peak_width: int = 2) -> List[Tuple[int, int]]:
    """Find peaks in projection profile."""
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


class TableDetector:
    """Detects table structures using projection-based methods."""

    def __init__(self,
                 v_peak_threshold: float = 80.0,
                 h_peak_threshold: float = 80.0,
                 gap_threshold: int = 15,
                 min_line_width: int = 2,
                 min_line_height: int = 2):
        """Initialize detector with parameters.

        Args:
            v_peak_threshold: Threshold percentage for vertical lines (0-100)
            h_peak_threshold: Threshold percentage for horizontal lines (0-100)
            gap_threshold: Maximum gap to merge continuous lines (pixels)
            min_line_width: Minimum width for vertical lines
            min_line_height: Minimum height for horizontal lines
        """
        self.v_peak_threshold = v_peak_threshold
        self.h_peak_threshold = h_peak_threshold
        self.gap_threshold = gap_threshold
        self.min_line_width = min_line_width
        self.min_line_height = min_line_height

    def detect(self, image: np.ndarray) -> TableRecognitionResult:
        """Detect table in image.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            TableRecognitionResult with detection results
        """
        return detect_table_lines(
            image,
            v_peak_threshold=self.v_peak_threshold,
            h_peak_threshold=self.h_peak_threshold,
            gap_threshold=self.gap_threshold,
            min_line_width=self.min_line_width,
            min_line_height=self.min_line_height
        )


def detect_table_lines(image: np.ndarray,
                       v_peak_threshold: float = 80.0,
                       h_peak_threshold: float = 80.0,
                       gap_threshold: int = 15,
                       min_line_width: int = 2,
                       min_line_height: int = 2) -> TableRecognitionResult:
    """Detect table grid lines using vertical and horizontal projections.

    Detection flow:
    1. Detect all horizontal lines
    2. Identify top and bottom outer borders by analyzing regions between lines
    3. Detect vertical lines within the horizontal border region

    Args:
        image: Input image (BGR or grayscale)
        v_peak_threshold: Threshold percentage for vertical lines (0-100)
        h_peak_threshold: Threshold percentage for horizontal lines (0-100)
        gap_threshold: Maximum gap to merge continuous lines (pixels)
        min_line_width: Minimum width for vertical lines
        min_line_height: Minimum height for horizontal lines

    Returns:
        TableRecognitionResult with detection results
    """
    # Convert to grayscale and binarize
    gray = ensure_gray(image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    img_height, img_width = image.shape[:2]

    def find_horizontal_outer_borders(lines: List[Tuple[int, int]]) -> Tuple[int, int]:
        """Find top and bottom outer borders from horizontal lines."""
        if len(lines) == 0:
            return -1, -1
        if len(lines) == 1:
            return 0, 0

        # Calculate spacing between consecutive lines
        spacings = []
        for i in range(len(lines) - 1):
            current_center = (lines[i][0] + lines[i][1]) // 2
            next_center = (lines[i+1][0] + lines[i+1][1]) // 2
            spacing = next_center - current_center
            spacings.append(spacing)

        # Find the largest group of evenly-spaced lines (table)
        min_table_lines = 4

        if len(lines) < min_table_lines:
            return 0, len(lines) - 1

        # Identify typical spacing by finding the median and filtering outliers
        median_spacing = np.median(spacings)
        outlier_threshold = median_spacing * 2.0
        is_outlier = [s > outlier_threshold for s in spacings]

        # Find the largest cluster of similar spacings (non-outliers)
        best_start = 0
        best_end = len(lines) - 1
        best_cv = float('inf')

        # Find valid starting positions (after outliers)
        valid_starts = []
        for i in range(len(lines) - min_table_lines + 1):
            if i == 0:
                valid_starts.append(i)
            elif is_outlier[i - 1]:
                valid_starts.append(i)

        for start in valid_starts:
            for end in range(start + min_table_lines - 1, len(lines)):
                # Check if any spacing in this range is an outlier
                range_outliers = is_outlier[start:end]
                if any(range_outliers):
                    break

                subset_spacings = spacings[start:end]
                if len(subset_spacings) < 2:
                    continue

                subset_mean = np.mean(subset_spacings)
                subset_std = np.std(subset_spacings)
                cv = subset_std / subset_mean if subset_mean > 0 else float('inf')

                line_count = end - start + 1

                # Check if this is a good table region (low coefficient of variation)
                if cv < 0.15:
                    if line_count > (best_end - best_start + 1) or \
                       (line_count == (best_end - best_start + 1) and cv < best_cv):
                        best_start = start
                        best_end = end
                        best_cv = cv

        return best_start, best_end

    # Step 1: Detect Horizontal Lines
    h_proj = np.sum(binary, axis=1)
    h_lines = detect_lines_1d_projection(h_proj, h_peak_threshold, min_line_height, gap_threshold)

    # Step 2: Determine Top and Bottom Outer Borders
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

    # Step 3: Detect Vertical Lines in Each Row
    row_vertical_lines = []

    for i in range(len(h_lines) - 1):
        row_top = h_lines[i][1]
        row_bottom = h_lines[i+1][0]
        row_height = row_bottom - row_top

        if row_height < 10:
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

    # Step 4: Determine Left and Right Outer Borders
    all_v_line_positions = []
    for row_data in row_vertical_lines:
        for (sx, ex) in row_data['v_lines']:
            center_x = (sx + ex) // 2
            all_v_line_positions.append(center_x)

    if len(all_v_line_positions) == 0:
        left_border_x = table_top
        right_border_x = table_bottom
        clusters = []
    else:
        # Cluster vertical lines to find consistent positions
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

        # The clusters with most occurrences are likely the table columns
        clusters.sort(key=lambda c: len(c), reverse=True)

        if len(clusters) >= 2:
            # Sort by position to get leftmost and rightmost
            clusters_by_pos = sorted(clusters, key=lambda c: np.mean(c))
            left_border_x = int(np.mean(clusters_by_pos[0]))
            right_border_x = int(np.mean(clusters_by_pos[-1]))
        elif len(clusters) == 1:
            left_border_x = right_border_x = int(np.mean(clusters[0]))
        else:
            left_border_x = right_border_x = img_width // 2

    # Draw Table Grid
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

    # Prepare return values
    all_v_lines = []
    v_proj_data = []

    for row_data in row_vertical_lines:
        all_v_lines.extend(row_data['v_lines'])

    # Create result
    result = TableRecognitionResult(
        vertical_lines=all_v_lines,
        horizontal_lines=h_lines,
        vertical_outer_flags=[],
        horizontal_outer_flags=h_outer_flags,
        result_image=result_image,
        h_projection=h_proj,
        h_proj_max=np.max(h_proj) if len(h_proj) > 0 else 1.0,
        v_proj_data=v_proj_data,
        table_top=table_top,
        table_bottom=table_bottom,
        table_left=left_border_x,
        table_right=right_border_x,
        v_peak_pct=v_peak_threshold,
        h_peak_pct=h_peak_threshold,
        image_height=img_height,
        image_width=img_width,
        v_vis_width=img_width
    )

    return result
