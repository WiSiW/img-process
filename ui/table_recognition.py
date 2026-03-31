"""
Table recognition module for detecting and processing multiple tables in images.
Supports detection of multiple independent tables within a single image.
"""
import numpy as np
import cv2
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QDoubleSpinBox, QDialogButtonBox, QMessageBox
)
from PyQt6.QtCore import Qt

from translations.i18n import _
from core.operations import detect_table_lines
from core.operations.ocr.detection import (
    vertical_projection, horizontal_projection, ensure_gray
)


@dataclass
class TableRegion:
    """Represents a detected table region."""
    table_id: int
    x: int
    y: int
    width: int
    height: int
    v_lines: List[Tuple[int, int]]
    h_lines: List[Tuple[int, int]]
    v_outer_flags: List[bool]
    h_outer_flags: List[bool]
    row_count: int
    col_count: int


@dataclass
class ProjectionData:
    """Stores projection data for a table region."""
    h_proj: np.ndarray
    h_proj_max: float
    v_proj_data: List[Dict]
    section_widths: Tuple[int, int, int, int]
    v_vis_width: int


class TableRecognitionDialog(QDialog):
    """Dialog for table recognition with peak threshold inputs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Table Recognition"))
        self.setMinimumWidth(300)
        self._setup_ui()

    def _setup_ui(self):
        """Setup the dialog UI."""
        layout = QVBoxLayout(self)

        # Description label
        desc_label = QLabel(_("Enter peak thresholds for table grid detection.\nHigher values detect stronger lines."))
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)

        # Form layout for inputs
        form_layout = QGridLayout()

        # Vertical Peak threshold
        form_layout.addWidget(QLabel(_("Vertical Peak (% of max):")), 0, 0)
        self.v_peak_spin = QDoubleSpinBox()
        self.v_peak_spin.setRange(1, 100)
        self.v_peak_spin.setValue(80)
        self.v_peak_spin.setSingleStep(5)
        self.v_peak_spin.setSuffix("%")
        form_layout.addWidget(self.v_peak_spin, 0, 1)

        # Horizontal Peak threshold
        form_layout.addWidget(QLabel(_("Horizontal Peak (% of max):")), 1, 0)
        self.h_peak_spin = QDoubleSpinBox()
        self.h_peak_spin.setRange(1, 100)
        self.h_peak_spin.setValue(80)
        self.h_peak_spin.setSingleStep(5)
        self.h_peak_spin.setSuffix("%")
        form_layout.addWidget(self.h_peak_spin, 1, 1)

        layout.addLayout(form_layout)

        # Info label
        info_label = QLabel(_("Vertical projection detects table columns.\nHorizontal projection detects table rows.\nMultiple tables will be detected automatically."))
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(info_label)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_values(self) -> tuple:
        """Get the threshold values."""
        return self.v_peak_spin.value(), self.h_peak_spin.value()


class TableRecognitionProcessor:
    """Processor for detecting and handling multiple tables in images."""

    def __init__(self):
        self.tables: List[TableRegion] = []
        self.projection_data: Dict[int, ProjectionData] = {}
        self._combined_image: Optional[np.ndarray] = None
        self._current_params: Dict[str, Any] = {}

    def detect_multiple_tables(self, image: np.ndarray,
                                v_peak_threshold: float = 80.0,
                                h_peak_threshold: float = 80.0) -> List[TableRegion]:
        """
        Detect multiple tables in the image.

        Strategy:
        1. Detect all horizontal lines across the image
        2. Group lines that form potential table regions
        3. For each region, detect vertical lines
        4. Validate regions to filter out noise

        Args:
            image: Input image
            v_peak_threshold: Threshold for vertical line detection
            h_peak_threshold: Threshold for horizontal line detection
            min_table_size_pct: Minimum table size as % of image dimensions

        Returns:
            List of detected TableRegion objects
        """
        self.tables = []

        # Get binary image
        gray = ensure_gray(image)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        img_h, img_w = binary.shape[:2]

        # Step 1: Detect all horizontal lines
        h_proj = horizontal_projection(binary)
        all_h_lines = self._detect_lines_from_projection(
            h_proj, h_peak_threshold, min_line_size=2, gap_threshold=15
        )

        if len(all_h_lines) < 2:
            return []

        # Step 2: Group horizontal lines into potential table regions
        # Lines that are close together likely belong to the same table
        table_regions = self._group_lines_into_tables(
            all_h_lines, img_h
        )

        # Step 3: For each potential table region, detect vertical lines
        table_id = 0
        for region_y_start, region_y_end, h_lines_in_region in table_regions:
            # Extract region for vertical line detection
            region_binary = binary[region_y_start:region_y_end, :]
            v_proj = vertical_projection(region_binary)

            v_lines = self._detect_lines_from_projection(
                v_proj, v_peak_threshold, min_line_size=2, gap_threshold=15
            )

            # Validate: need at least 2 vertical lines for a table
            if len(v_lines) < 2:
                continue

            # Adjust vertical lines to absolute coordinates
            v_lines_absolute = [(x, x2) for x, x2 in v_lines]

            # Adjust horizontal lines to absolute coordinates
            h_lines_absolute = [(y + region_y_start, y2 + region_y_start)
                                for y, y2 in h_lines_in_region]

            # Calculate outer flags
            v_outer = [i == 0 or i == len(v_lines) - 1 for i in range(len(v_lines))]
            h_outer = [i == 0 or i == len(h_lines_in_region) - 1
                        for i in range(len(h_lines_in_region))]

            # Get table boundaries
            table_x = min((s + e) // 2 for s, e in v_lines_absolute)
            table_w = max((s + e) // 2 for s, e in v_lines_absolute) - table_x
            table_y = region_y_start
            table_h = region_y_end - region_y_start

            table = TableRegion(
                table_id=table_id,
                x=table_x,
                y=table_y,
                width=table_w,
                height=table_h,
                v_lines=v_lines_absolute,
                h_lines=h_lines_absolute,
                v_outer_flags=v_outer,
                h_outer_flags=h_outer,
                row_count=len(h_lines_in_region) - 1,
                col_count=len(v_lines) - 1
            )

            self.tables.append(table)
            table_id += 1

        return self.tables

    def _detect_lines_from_projection(self, projection: np.ndarray,
                                        threshold_pct: float,
                                        min_line_size: int = 2,
                                        gap_threshold: int = 15) -> List[Tuple[int, int]]:
        """Detect lines from 1D projection profile."""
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

    def _group_lines_into_tables(self, h_lines: List[Tuple[int, int]],
                                    img_height: int) -> List[Tuple[int, int, List[Tuple[int, int]]]]:
        """
        Group horizontal lines into table regions.

        Returns:
            List of (region_start_y, region_end_y, lines_in_region)
        """
        if len(h_lines) < 2:
            return []

        # Fixed minimum table height (50 pixels or 5% of image height, whichever is larger)
        min_table_height = max(50, int(img_height * 0.05))

        # Find large gaps that separate different tables
        table_regions = []
        current_region_lines = [h_lines[0]]
        region_start = h_lines[0][0]

        for i in range(1, len(h_lines)):
            prev_end = current_region_lines[-1][1]
            curr_start = h_lines[i][0]
            gap = curr_start - prev_end

            # If gap is large enough, consider it a table separator
            # Also check if current region has enough lines for a table (at least 2)
            if gap > min_table_height and len(current_region_lines) >= 2:
                # End current region
                region_end = current_region_lines[-1][1]
                if region_end - region_start >= min_table_height:
                    table_regions.append((region_start, region_end, current_region_lines.copy()))

                # Start new region
                current_region_lines = [h_lines[i]]
                region_start = h_lines[i][0]
            else:
                current_region_lines.append(h_lines[i])

        # Don't forget the last region
        if len(current_region_lines) >= 2:
            region_end = current_region_lines[-1][1]
            if region_end - region_start >= min_table_height:
                table_regions.append((region_start, region_end, current_region_lines))

        return table_regions

    def process_tables(self, image: np.ndarray,
                        v_peak_pct: float = 80.0,
                        h_peak_pct: float = 80.0) -> Tuple[np.ndarray, str]:
        """
        Process all detected tables and create visualization.

        Layout for multiple tables: Stack tables vertically with spacing.
        Each table shows: Image | H-Proj | Row Regions | V-Proj

        Returns:
            (combined_image, description)
        """
        # Detect tables
        tables = self.detect_multiple_tables(image, v_peak_pct, h_peak_pct)

        if not tables:
            return None, "No tables detected"

        # Store parameters
        self._current_params = {
            'v_peak_pct': v_peak_pct,
            'h_peak_pct': h_peak_pct
        }

        # Process each table and create combined visualization
        return self._create_multi_table_visualization(image, tables)

    def _create_multi_table_visualization(self, image: np.ndarray,
                                            tables: List[TableRegion]) -> Tuple[np.ndarray, str]:
        """Create visualization for multiple tables."""
        gray = ensure_gray(image)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        img_h, img_w = binary.shape[:2]

        h_vis_width = 200
        v_vis_width = img_w  # Same width as image

        table_visualizations = []
        total_height = 0
        max_width = 0

        for table in tables:
            vis = self._create_single_table_visualization(
                image, binary, table, h_vis_width, v_vis_width
            )
            table_visualizations.append(vis)
            total_height += vis.shape[0] + 30  # 30px spacing between tables
            max_width = max(max_width, vis.shape[1])

        # Create combined canvas
        combined = np.zeros((total_height, max_width, 3), dtype=np.uint8)
        combined[:] = (240, 240, 240)

        # Place each table visualization
        current_y = 10
        for i, vis in enumerate(table_visualizations):
            # Add table label
            label = f"Table {i + 1}"
            cv2.putText(combined, label, (10, current_y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # Place visualization
            current_y += 30
            h, w = vis.shape[:2]
            combined[current_y:current_y+h, 10:10+w] = vis
            current_y += h + 10

            # Add separator line
            if i < len(table_visualizations) - 1:
                cv2.line(combined, (0, current_y), (max_width, current_y), (100, 100, 100), 2)
                current_y += 10

        # Trim excess height
        combined = combined[:current_y, :]

        # Create description
        desc = f"Detected {len(tables)} table(s): "
        for i, t in enumerate(tables):
            desc += f"T{i+1}({t.row_count}x{t.col_count}) "

        self._combined_image = combined
        return combined, desc

    def _create_single_table_visualization(self, image: np.ndarray,
                                            binary: np.ndarray,
                                            table: TableRegion,
                                            h_vis_width: int,
                                            v_vis_width: int) -> np.ndarray:
        """Create visualization for a single table."""
        img_h, img_w = binary.shape[:2]
        h_lines = table.h_lines
        v_lines = table.v_lines

        # Extract table region from image
        table_region = image[table.y:table.y+table.height, table.x:table.x+table.width]
        region_h, region_w = table_region.shape[:2]

        # ========== HORIZONTAL PROJECTION ==========
        h_proj = horizontal_projection(binary[table.y:table.y+table.height, :])
        max_h = np.max(h_proj) if np.max(h_proj) > 0 else 1

        h_vis = np.zeros((region_h, h_vis_width), dtype=np.uint8)
        for y in range(min(len(h_proj), region_h)):
            val = h_proj[y]
            bar_len = int((val / max_h) * (h_vis_width - 10))
            if bar_len > 0:
                cv2.line(h_vis, (0, y), (bar_len, y), 255, 1)

        # Mark horizontal lines
        for idx, (start, end) in enumerate(h_lines):
            rel_y = (start + end) // 2 - table.y
            if 0 <= rel_y < region_h:
                color = 128 if table.h_outer_flags[idx] else 200
                cv2.line(h_vis, (0, rel_y), (h_vis_width - 1, rel_y), color, 2)

        # ========== ROW REGIONS ==========
        row_regions = np.zeros((region_h, region_w, 3), dtype=np.uint8)
        row_regions[:] = (240, 240, 240)

        if len(h_lines) >= 2:
            for i in range(len(h_lines) - 1):
                row_top = h_lines[i][1] - table.y
                row_bottom = h_lines[i+1][0] - table.y
                row_height = row_bottom - row_top

                if row_height > 5 and row_top >= 0 and row_bottom <= region_h:
                    row_img = table_region[row_top:row_bottom, :]
                    if len(row_img.shape) == 2:
                        row_img = cv2.cvtColor(row_img, cv2.COLOR_GRAY2BGR)
                    elif row_img.shape[2] == 4:
                        row_img = cv2.cvtColor(row_img, cv2.COLOR_RGBA2BGR)
                    row_regions[row_top:row_bottom, :min(row_img.shape[1], region_w)] = \
                        row_img[:, :min(row_img.shape[1], region_w)]

        # ========== VERTICAL PROJECTION ==========
        v_projs_combined = np.zeros((region_h, v_vis_width), dtype=np.uint8)
        v_proj_data = []

        if len(h_lines) >= 2:
            for i in range(len(h_lines) - 1):
                row_top = h_lines[i][1]
                row_bottom = h_lines[i+1][0]
                row_height = row_bottom - row_top

                if row_height > 5:
                    row_binary = binary[row_top:row_bottom, :]
                    row_v_proj = vertical_projection(row_binary)
                    row_max_v = np.max(row_v_proj) if np.max(row_v_proj) > 0 else 1

                    v_proj_data.append({
                        'row_idx': i,
                        'row_top': row_top - table.y,
                        'row_bottom': row_bottom - table.y,
                        'projection': row_v_proj,
                        'max_val': row_max_v
                    })

                    row_v_vis = np.zeros((row_height, v_vis_width), dtype=np.uint8)
                    for col_idx in range(min(len(row_v_proj), img_w)):
                        val = row_v_proj[col_idx]
                        bar_height = int((val / row_max_v) * (row_height - 5))
                        if bar_height > 0:
                            vis_col = col_idx
                            if 0 <= vis_col < v_vis_width:
                                y_bottom = row_height - 1
                                y_top = max(0, row_height - 1 - bar_height)
                                rel_y_bottom = row_top - table.y + y_bottom
                                rel_y_top = row_top - table.y + y_top
                                if rel_y_bottom < region_h:
                                    cv2.line(v_projs_combined,
                                            (vis_col, rel_y_bottom),
                                            (vis_col, max(0, rel_y_top)), 255, 1)

        # Mark vertical lines
        for idx, (start, end) in enumerate(v_lines):
            line_x = (start + end) // 2
            if 0 <= line_x < v_vis_width:
                color = 128 if table.v_outer_flags[idx] else 200
                cv2.line(v_projs_combined, (line_x, 0), (line_x, region_h - 1), color, 2)

        # Store projection data for this table
        self.projection_data[table.table_id] = ProjectionData(
            h_proj=h_proj,
            h_proj_max=max_h,
            v_proj_data=v_proj_data,
            section_widths=(region_w, h_vis_width, region_w, v_vis_width),
            v_vis_width=v_vis_width
        )

        # Combine sections
        if len(table_region.shape) == 2:
            table_region = cv2.cvtColor(table_region, cv2.COLOR_GRAY2BGR)
        elif table_region.shape[2] == 4:
            table_region = cv2.cvtColor(table_region, cv2.COLOR_RGBA2BGR)

        h_vis_bgr = cv2.cvtColor(h_vis, cv2.COLOR_GRAY2BGR)
        v_projs_bgr = cv2.cvtColor(v_projs_combined, cv2.COLOR_GRAY2BGR)

        total_width = region_w + h_vis_width + region_w + v_vis_width
        combined = np.zeros((region_h, total_width, 3), dtype=np.uint8)
        combined[:] = (255, 255, 255)

        # Layout: Image | H-Proj | Row Regions | V-Proj
        combined[0:region_h, 0:region_w] = table_region
        combined[0:region_h, region_w:region_w+h_vis_width] = h_vis_bgr
        combined[0:region_h, region_w+h_vis_width:region_w+h_vis_width+region_w] = row_regions
        combined[0:region_h, region_w+h_vis_width+region_w:] = v_projs_bgr

        # Separators
        cv2.line(combined, (region_w, 0), (region_w, region_h-1), (0, 0, 0), 2)
        cv2.line(combined, (region_w+h_vis_width, 0), (region_w+h_vis_width, region_h-1), (0, 0, 0), 2)
        cv2.line(combined, (region_w+h_vis_width+region_w, 0),
                (region_w+h_vis_width+region_w, region_h-1), (0, 0, 0), 2)

        # Labels
        cv2.putText(combined, "Image", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(combined, "H-Proj", (region_w+10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(combined, "Rows", (region_w+h_vis_width+10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(combined, "V-Proj", (region_w+h_vis_width+region_w+10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        return combined

    def get_table_info(self) -> str:
        """Get formatted information about detected tables."""
        if not self.tables:
            return "No tables detected"

        info = f"=== {len(self.tables)} Table(s) Detected ===\n\n"
        for t in self.tables:
            info += f"Table {t.table_id + 1}:\n"
            info += f"  Position: ({t.x}, {t.y})\n"
            info += f"  Size: {t.width}x{t.height}\n"
            info += f"  Rows: {t.row_count} (Horizontal lines: {len(t.h_lines)})\n"
            info += f"  Cols: {t.col_count} (Vertical lines: {len(t.v_lines)})\n\n"

        return info

    def handle_click(self, x: int, y: int) -> Optional[str]:
        """Handle click on the combined visualization."""
        if self._combined_image is None:
            return None

        # Find which table was clicked
        # This is simplified - actual implementation would track table regions
        return f"Clicked at ({x}, {y})"

    def get_combined_image(self) -> Optional[np.ndarray]:
        """Get the combined visualization image."""
        return self._combined_image

    def get_tables(self) -> List[TableRegion]:
        """Get list of detected tables."""
        return self.tables

    def clear(self):
        """Clear all data."""
        self.tables = []
        self.projection_data = {}
        self._combined_image = None
        self._current_params = {}
