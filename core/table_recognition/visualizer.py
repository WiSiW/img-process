"""
Visualization utilities for table recognition results.
"""
from typing import Tuple, List, Optional
import numpy as np
import cv2

from .models import TableRecognitionResult
from .detector import vertical_projection, horizontal_projection


def ensure_gray(image: np.ndarray) -> np.ndarray:
    """Ensure image is grayscale."""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


class TableVisualizer:
    """Visualizes table recognition results with projections."""

    def __init__(self, h_vis_width: int = 200):
        """Initialize visualizer.

        Args:
            h_vis_width: Width for horizontal projection visualization
        """
        self.h_vis_width = h_vis_width

    def create_visualization(self,
                              image: np.ndarray,
                              result: TableRecognitionResult,
                              binary: Optional[np.ndarray] = None) -> np.ndarray:
        """Create full visualization with projections.

        Layout: Image | H-Proj | Row Regions | V-Proj per row

        Args:
            image: Original image
            result: Table recognition result
            binary: Pre-computed binary image (optional)

        Returns:
            Combined visualization image
        """
        h, w = image.shape[:2]

        # Get binary image
        if binary is None:
            gray = ensure_gray(image)
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        v_lines = result.vertical_lines
        h_lines = result.horizontal_lines

        # ========== MIDDLE: Horizontal Projection ==========
        h_proj_for_hlines = horizontal_projection(binary)
        max_h = np.max(h_proj_for_hlines) if np.max(h_proj_for_hlines) > 0 else 1

        h_vis_width = self.h_vis_width
        h_vis = np.zeros((h, h_vis_width), dtype=np.uint8)

        # Draw horizontal projection as horizontal bars
        for y in range(min(len(h_proj_for_hlines), h)):
            val = h_proj_for_hlines[y]
            bar_len = int((val / max_h) * (h_vis_width - 10))
            if bar_len > 0:
                cv2.line(h_vis, (0, y), (bar_len, y), 255, 1)

        # Mark detected horizontal lines
        for idx, (start, end) in enumerate(h_lines):
            line_y = (start + end) // 2
            if 0 <= line_y < h:
                color = 128 if idx == 0 or idx == len(h_lines) - 1 else 200
                cv2.line(h_vis, (0, line_y), (h_vis_width - 1, line_y), color, 2)

        # ========== MIDDLE-RIGHT: Extracted row regions ==========
        row_regions = np.zeros((h, w, 3), dtype=np.uint8)
        row_regions[:] = (240, 240, 240)  # Light gray background

        if len(h_lines) >= 2:
            for i in range(len(h_lines) - 1):
                row_top = h_lines[i][1]
                row_bottom = h_lines[i+1][0]
                row_height = row_bottom - row_top

                if row_height > 5:
                    # Extract the row region from the original image
                    row_region = image[row_top:row_bottom, :]
                    # Convert to RGB if needed
                    if len(row_region.shape) == 2:
                        row_region = cv2.cvtColor(row_region, cv2.COLOR_GRAY2BGR)
                    elif row_region.shape[2] == 4:
                        row_region = cv2.cvtColor(row_region, cv2.COLOR_RGBA2BGR)
                    # Place at corresponding Y position (aligned with image)
                    if row_top + row_height <= h:
                        row_regions[row_top:row_bottom, :] = row_region

        # ========== RIGHT: Vertical Projection per row ==========
        v_vis_width = w  # Same width as image for better visualization
        v_projs_combined = np.zeros((h, v_vis_width), dtype=np.uint8)
        v_proj_data = []

        if len(h_lines) >= 2:
            for i in range(len(h_lines) - 1):
                row_top = h_lines[i][1]
                row_bottom = h_lines[i+1][0]
                row_height = row_bottom - row_top

                if row_height > 5:
                    # Get vertical projection for this row
                    row_binary = binary[row_top:row_bottom, :]
                    row_v_proj = vertical_projection(row_binary)
                    row_max_v = np.max(row_v_proj) if np.max(row_v_proj) > 0 else 1

                    # Store data
                    v_proj_data.append({
                        'row_idx': i,
                        'row_top': row_top,
                        'row_bottom': row_bottom,
                        'projection': row_v_proj,
                        'max_val': row_max_v
                    })

                    # Draw vertical projection as VERTICAL bars for this row
                    row_v_vis = np.zeros((row_height, v_vis_width), dtype=np.uint8)

                    for col_idx in range(min(len(row_v_proj), w)):
                        val = row_v_proj[col_idx]
                        bar_height = int((val / row_max_v) * (row_height - 5))
                        if bar_height > 0:
                            vis_col = col_idx
                            if 0 <= vis_col < v_vis_width:
                                y_bottom = row_height - 1
                                y_top = max(0, row_height - 1 - bar_height)
                                cv2.line(row_v_vis, (vis_col, y_bottom), (vis_col, y_top), 255, 1)

                    # Place at corresponding Y position (aligned with image)
                    if row_top + row_height <= h:
                        v_projs_combined[row_top:row_bottom, 0:v_vis_width] = row_v_vis

        # Mark detected vertical lines (full height)
        for idx, (start, end) in enumerate(v_lines):
            line_x = (start + end) // 2
            if 0 <= line_x < v_vis_width:
                color = 128 if idx == 0 or idx == len(v_lines) - 1 else 200
                cv2.line(v_projs_combined, (line_x, 0), (line_x, h - 1), color, 2)

        # Combine images
        result_bgr = cv2.cvtColor(result.result_image, cv2.COLOR_RGB2BGR) if len(result.result_image.shape) == 3 else cv2.cvtColor(result.result_image, cv2.COLOR_GRAY2BGR)
        h_vis_bgr = cv2.cvtColor(h_vis, cv2.COLOR_GRAY2BGR)
        v_projs_bgr = cv2.cvtColor(v_projs_combined, cv2.COLOR_GRAY2BGR)

        # New layout: Image | H-Proj | Row Regions | V-Proj per row
        total_width = w + h_vis_width + w + v_vis_width

        # Create canvas
        combined = np.zeros((h, total_width, 3), dtype=np.uint8)
        combined[:] = (255, 255, 255)

        # Left: Original image with detection results
        combined[0:h, 0:w] = result_bgr

        # Middle-left: Horizontal projection
        combined[0:h, w:w+h_vis_width] = h_vis_bgr

        # Middle-right: Row regions
        combined[0:h, w+h_vis_width:w+h_vis_width+w] = row_regions

        # Right: Vertical projection per row
        combined[0:h, w+h_vis_width+w:w+h_vis_width+w+v_vis_width] = v_projs_bgr

        # Add separator lines
        cv2.line(combined, (w, 0), (w, h-1), (0, 0, 0), 2)
        cv2.line(combined, (w+h_vis_width, 0), (w+h_vis_width, h-1), (0, 0, 0), 2)
        cv2.line(combined, (w+h_vis_width+w, 0), (w+h_vis_width+w, h-1), (0, 0, 0), 2)

        # Add labels
        cv2.putText(combined, "Image", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "H-Proj", (w+10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "Rows", (w+h_vis_width+10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "V-Proj", (w+h_vis_width+w+10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Update result with projection data
        result.h_projection = h_proj_for_hlines
        result.h_proj_max = max_h
        result.v_proj_data = v_proj_data
        result.section_widths = (w, h_vis_width, w, v_vis_width)
        result.v_vis_width = v_vis_width

        return combined


def create_projection_visualization(image: np.ndarray,
                                     v_lines: List[Tuple[int, int]],
                                     h_lines: List[Tuple[int, int]],
                                     v_peak_pct: float = 80.0,
                                     h_peak_pct: float = 80.0,
                                     h_vis_width: int = 200) -> Tuple[np.ndarray, TableRecognitionResult]:
    """Create visualization with projections for table recognition.

    Args:
        image: Input image
        v_lines: Vertical line positions
        h_lines: Horizontal line positions
        v_peak_pct: Vertical peak threshold percentage
        h_peak_pct: Horizontal peak threshold percentage
        h_vis_width: Width for horizontal projection visualization

    Returns:
        Tuple of (combined visualization image, TableRecognitionResult)
    """
    # Create a minimal result object
    from .detector import detect_table_lines

    result = detect_table_lines(image, v_peak_pct, h_peak_pct)

    # Create visualizer and generate visualization
    visualizer = TableVisualizer(h_vis_width=h_vis_width)
    combined = visualizer.create_visualization(image, result)

    return combined, result
