"""
Table recognition dialog for visualizing and interacting with table detection results.
"""
from typing import Callable, Optional
import numpy as np
import cv2

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QDoubleSpinBox, QDialogButtonBox, QMessageBox
)
from PyQt6.QtCore import Qt

from translations.i18n import _
from core.table_recognition import TableDetector, TableVisualizer, TableRecognitionResult
from core.table_recognition.detector import vertical_projection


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
        info_label = QLabel(_("Vertical projection detects table columns.\nHorizontal projection detects table rows."))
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


class TableRecognitionResultDialog(QDialog):
    """Dialog for displaying table recognition results and projection details."""

    def __init__(self, result_data: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Table Recognition Result"))
        self.result_data = result_data
        self.setMinimumWidth(400)
        self.setMinimumHeight(300)
        self._setup_ui()

    def _setup_ui(self):
        """Setup the dialog UI."""
        layout = QVBoxLayout(self)

        # Result text
        self.result_text = QLabel()
        self.result_text.setWordWrap(True)
        self.result_text.setTextFormat(Qt.TextFormat.PlainText)
        self._build_result_text()
        layout.addWidget(self.result_text)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _build_result_text(self):
        """Build the result text display."""
        data = self.result_data

        lines = []
        lines.append(f"=== { _('Table Grid Detection') } ===\n")
        lines.append(f"{ _('Vertical Peak') }: {data.get('v_peak_pct', 80)}%, "
                    f"{ _('Horizontal Peak') }: {data.get('h_peak_pct', 80)}%\n")

        v_lines = data.get('v_lines', [])
        h_lines = data.get('h_lines', [])

        lines.append(f"{ _('Vertical lines') }: {len(v_lines)}\n")
        for idx, (start, end) in enumerate(v_lines):
            line_type = _('Outer') if idx == 0 or idx == len(v_lines) - 1 else _('Inner')
            lines.append(f"  [V{idx+1}] x={(start+end)//2} - {line_type}\n")

        lines.append(f"{ _('Horizontal lines') }: {len(h_lines)}\n")
        for idx, (start, end) in enumerate(h_lines):
            line_type = _('Outer') if idx == 0 or idx == len(h_lines) - 1 else _('Inner')
            lines.append(f"  [H{idx+1}] y={(start+end)//2} - {line_type}\n")

        lines.append(f"\n{ _('Click on the image to view projection details') }")

        self.result_text.setText("".join(lines))


class TableRecognitionController:
    """Controller for table recognition operations.

    Handles the workflow of detecting tables and creating visualizations.
    """

    def __init__(self):
        self._table_result: Optional[TableRecognitionResult] = None
        self._result_data: Optional[dict] = None

    def detect_table(self, image: np.ndarray,
                     v_peak_pct: float = 80.0,
                     h_peak_pct: float = 80.0) -> tuple:
        """Detect table in image.

        Args:
            image: Input image
            v_peak_pct: Vertical peak threshold percentage
            h_peak_pct: Horizontal peak threshold percentage

        Returns:
            Tuple of (visualization_image, TableRecognitionResult)
        """
        # Create detector
        detector = TableDetector(
            v_peak_threshold=v_peak_pct,
            h_peak_threshold=h_peak_pct
        )

        # Detect table
        result = detector.detect(image)

        # Create visualizer
        visualizer = TableVisualizer(h_vis_width=200)

        # Get binary image for projection calculation
        from core.table_recognition.visualizer import ensure_gray
        gray = ensure_gray(image)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Create visualization
        combined = visualizer.create_visualization(image, result, binary)

        # Store result for click handling
        self._table_result = result
        self._result_data = {
            'v_lines': result.vertical_lines,
            'h_lines': result.horizontal_lines,
            'v_peak_pct': result.v_peak_pct,
            'h_peak_pct': result.h_peak_pct,
            'image_shape': (result.image_height, result.image_width),
        }

        return combined, result

    def get_result_data(self) -> Optional[dict]:
        """Get the stored result data for click detection."""
        return self._result_data

    def get_table_result(self) -> Optional[TableRecognitionResult]:
        """Get the table recognition result."""
        return self._table_result

    def handle_image_click(self, x: int, y: int, parent=None) -> str:
        """Handle click on the visualization image.

        Args:
            x: X coordinate of click
            y: Y coordinate of click
            parent: Parent widget for dialogs

        Returns:
            Detail message string
        """
        if self._table_result is None:
            return "No table recognition data available"

        result = self._table_result
        img_h, img_w = result.image_height, result.image_width

        # Get section info
        section, section_x, section_y = result.get_section_coordinates(x, y)
        w, h_vis_width, rows_width, v_vis_width = result.section_widths

        # Build detail message
        lines = []
        lines.append(f"Click Position: ({x}, {y})\n")
        lines.append(f"Section: {section.upper()}\n\n")

        if section == "image":
            lines.append(f"Image Coordinates:\n")
            lines.append(f"  X: {section_x}\n")
            lines.append(f"  Y: {section_y}\n")

            # Check if click is near any detected line
            for idx, (start, end) in enumerate(result.vertical_lines):
                center = (start + end) // 2
                if abs(section_x - center) < 10:
                    line_type = "Outer" if idx == 0 or idx == len(result.vertical_lines) - 1 else "Inner"
                    lines.append(f"  Near Vertical Line V{idx+1} (x={center}, {line_type})\n")

            for idx, (start, end) in enumerate(result.horizontal_lines):
                center = (start + end) // 2
                if abs(section_y - center) < 10:
                    is_outer = result.horizontal_outer_flags[idx] if idx < len(result.horizontal_outer_flags) else False
                    line_type = "Outer" if is_outer else "Inner"
                    lines.append(f"  Near Horizontal Line H{idx+1} (y={center}, {line_type})\n")

        elif section == "h_proj":
            # Show horizontal projection info
            if result.h_projection is not None and 0 <= section_y < len(result.h_projection):
                h_val = result.h_projection[section_y]
                h_pct = (h_val / result.h_proj_max) * 100 if result.h_proj_max > 0 else 0
                lines.append(f"Horizontal Projection at Y={section_y}:\n")
                lines.append(f"  Value: {h_val:.0f}\n")
                lines.append(f"  % of Max: {h_pct:.1f}%\n")
                lines.append(f"  Threshold ({result.h_peak_pct}%): {result.h_proj_max * result.h_peak_pct / 100:.0f}\n")
                if h_pct >= result.h_peak_pct:
                    lines.append(f"  Status: ABOVE threshold (row detected)\n")
                else:
                    lines.append(f"  Status: Below threshold\n")

                # Check if click is near any detected horizontal line
                for idx, (start, end) in enumerate(result.horizontal_lines):
                    center = (start + end) // 2
                    if abs(section_y - center) < 5:
                        is_outer = result.horizontal_outer_flags[idx] if idx < len(result.horizontal_outer_flags) else False
                        line_type = "Outer" if is_outer else "Inner"
                        lines.append(f"\n  Near Horizontal Line H{idx+1} (y={center}, {line_type})\n")

        elif section == "rows":
            # Show row regions info
            lines.append(f"Row Region at Y={section_y}:\n")
            lines.append(f"  X (within row): {section_x}\n")

            # Find which row was clicked
            clicked_row_idx = -1
            for idx in range(len(result.horizontal_lines) - 1):
                row_top = result.horizontal_lines[idx][1]
                row_bottom = result.horizontal_lines[idx + 1][0]
                if row_top <= section_y <= row_bottom:
                    clicked_row_idx = idx
                    break

            if clicked_row_idx >= 0:
                row_top = result.horizontal_lines[clicked_row_idx][1]
                row_bottom = result.horizontal_lines[clicked_row_idx + 1][0]
                lines.append(f"\n  In Row {clicked_row_idx + 1}:\n")
                lines.append(f"    Row Y range: {row_top} - {row_bottom}\n")
                lines.append(f"    Row height: {row_bottom - row_top}px\n")

                # Check if near vertical lines within this row
                for v_idx, (start, end) in enumerate(result.vertical_lines):
                    center = (start + end) // 2
                    if abs(section_x - center) < 10:
                        line_type = "Outer" if v_idx == 0 or v_idx == len(result.vertical_lines) - 1 else "Inner"
                        lines.append(f"\n    Near Vertical Line V{v_idx+1} (x={center}, {line_type})\n")

        elif section == "v_proj":
            # Show vertical projection per row info
            clicked_row = None
            for row_data in result.v_proj_data:
                if row_data['row_top'] <= section_y <= row_data['row_bottom']:
                    clicked_row = row_data
                    break

            if clicked_row:
                row_idx = clicked_row['row_idx']
                row_top = clicked_row['row_top']
                row_bottom = clicked_row['row_bottom']
                v_proj = clicked_row['projection']
                max_v = clicked_row['max_val']

                row_height = row_bottom - row_top
                rel_y = section_y - row_top

                lines.append(f"Row {row_idx + 1} (Y={row_top}-{row_bottom}):\n")

                # Map section_x to column index
                if len(v_proj) > 0:
                    col_idx = int((section_x / v_vis_width) * len(v_proj))
                    col_idx = max(0, min(col_idx, len(v_proj) - 1))
                    v_val = v_proj[col_idx]
                    v_pct = (v_val / max_v) * 100 if max_v > 0 else 0
                    lines.append(f"  Vertical Projection at X≈{col_idx}:\n")
                    lines.append(f"    Value: {v_val:.0f}\n")
                    lines.append(f"    % of Max: {v_pct:.1f}%\n")
                    lines.append(f"    Threshold ({result.v_peak_pct}%): {max_v * result.v_peak_pct / 100:.0f}\n")
                    if v_pct >= result.v_peak_pct:
                        lines.append(f"    Status: ABOVE threshold (character/column detected)\n")
                    else:
                        lines.append(f"    Status: Below threshold\n")

                    # Map column index back to image X coordinate
                    img_x = section_x if v_vis_width == img_w else int((col_idx / len(v_proj)) * img_w)
                    if 0 <= img_x < img_w:
                        lines.append(f"\n  Corresponding Image X: {img_x}\n")
            else:
                lines.append("Click on a valid row area to see vertical projection details\n")

        return "".join(lines)

    def clear(self):
        """Clear stored results."""
        self._table_result = None
        self._result_data = None
