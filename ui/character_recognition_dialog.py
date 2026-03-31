"""
Interactive Image Recognition Dialog for multi-step projection-based detection.
"""
import numpy as np
import cv2

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QGroupBox, QDoubleSpinBox, QGridLayout,
    QSplitter, QWidget, QDialogButtonBox, QFrame, QMessageBox
)
from PyQt6.QtGui import QImage, QPixmap, QColor, QPainter, QPen
from PyQt6.QtCore import Qt, QSize

from translations.i18n import _
from core.operations.ocr.detection import vertical_projection, horizontal_projection, ensure_gray


class InteractiveRecognitionDialog(QDialog):
    """Interactive dialog for image recognition with step-by-step projection adjustment."""

    def __init__(self, image: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Image Recognition"))
        self.setMinimumSize(1400, 900)

        self.original_image = image.copy()
        self.gray = ensure_gray(image)
        a, self.binary = cv2.threshold(self.gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        self.img_h, self.img_w = self.binary.shape[:2]

        # Projections
        self.h_proj = horizontal_projection(self.binary)
        self.max_h = np.max(self.h_proj) if np.max(self.h_proj) > 0 else 1

        # Detected data
        self.image_rows = []  # List of (y_start, y_end)
        self.detected_regions = []  # List of (x, y, w, h)

        # Current step
        self.current_step = 0  # 0: init, 1: h-projection, 2: rows detected, 3: v-projection, 4: final result

        self._setup_ui()
        self._show_initial_params()

    def _setup_ui(self):
        """Setup the UI components."""
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # Top control panel
        self.control_panel = QWidget()
        control_layout = QHBoxLayout(self.control_panel)
        control_layout.setContentsMargins(5, 5, 5, 5)

        # Step indicator
        self.step_label = QLabel(_("Step 1: Set Horizontal Peak Threshold"))
        self.step_label.setStyleSheet("""
            QLabel {
                background-color: #4a90d9;
                color: white;
                padding: 10px 20px;
                font-weight: bold;
                font-size: 14px;
                border-radius: 4px;
            }
        """)
        control_layout.addWidget(self.step_label)

        # Threshold controls (initially hidden)
        self.h_threshold_group = QGroupBox(_("Horizontal Peak Threshold"))
        h_thresh_layout = QHBoxLayout(self.h_threshold_group)
        self.h_threshold_spin = QDoubleSpinBox()
        self.h_threshold_spin.setRange(1.0, 100.0)
        self.h_threshold_spin.setValue(30.0)
        self.h_threshold_spin.setSuffix("%")
        self.h_threshold_spin.valueChanged.connect(self._update_h_preview)
        h_thresh_layout.addWidget(self.h_threshold_spin)

        self.btn_h_confirm = QPushButton(_("Confirm"))
        self.btn_h_confirm.clicked.connect(self._confirm_h_threshold)
        h_thresh_layout.addWidget(self.btn_h_confirm)

        control_layout.addWidget(self.h_threshold_group)
        self.h_threshold_group.hide()

        # Vertical threshold controls
        self.v_threshold_group = QGroupBox(_("Vertical Peak Threshold"))
        v_thresh_layout = QHBoxLayout(self.v_threshold_group)
        self.v_threshold_spin = QDoubleSpinBox()
        self.v_threshold_spin.setRange(1.0, 100.0)
        self.v_threshold_spin.setValue(30.0)
        self.v_threshold_spin.setSuffix("%")
        self.v_threshold_spin.valueChanged.connect(self._update_v_preview)
        v_thresh_layout.addWidget(self.v_threshold_spin)

        self.btn_v_confirm = QPushButton(_("Confirm"))
        self.btn_v_confirm.clicked.connect(self._confirm_v_threshold)
        v_thresh_layout.addWidget(self.btn_v_confirm)

        control_layout.addWidget(self.v_threshold_group)
        self.v_threshold_group.hide()

        # Action buttons
        self.btn_reset = QPushButton(_("Reset"))
        self.btn_reset.clicked.connect(self._reset)
        control_layout.addWidget(self.btn_reset)

        self.btn_finish = QPushButton(_("Finish"))
        self.btn_finish.clicked.connect(self._finish)
        self.btn_finish.setEnabled(False)
        control_layout.addWidget(self.btn_finish)

        self.btn_cancel = QPushButton(_("Cancel"))
        self.btn_cancel.clicked.connect(self.reject)
        control_layout.addWidget(self.btn_cancel)

        control_layout.addStretch()
        layout.addWidget(self.control_panel)

        # Main scroll area for image display
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setWidget(self.image_label)

        layout.addWidget(self.scroll_area, 1)

        # Info label
        self.info_label = QLabel("")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)

        # Click info label (for showing click point details)
        self.click_info_label = QLabel(_("Click on projection to see details"))
        self.click_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.click_info_label.setStyleSheet("color: blue; font-size: 12px; padding: 5px;")
        layout.addWidget(self.click_info_label)

        # Enable mouse tracking on image label
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self._on_image_click

        # Store click position info
        self.click_x = -1
        self.click_y = -1

    def _on_image_click(self, event):
        """Handle mouse click on image to show projection details."""
        if not self.image_label.pixmap():
            return

        # Get click position
        pos = event.pos()
        x = pos.x()
        y = pos.y()

        self.click_x = x
        self.click_y = y

        # Determine which panel was clicked based on current step and x position
        if self.current_step == 1:
            # Layout: Original | H-Projection
            self._handle_h_proj_click(x, y)
        elif self.current_step >= 3:
            # Step 3+: Original | H-Proj | Rows | V-Proj
            self._handle_v_proj_click(x, y)

    def _handle_h_proj_click(self, x, y):
        """Handle click on horizontal projection view."""
        img_w = self.img_w

        if x < img_w:
            # Clicked on original image
            if 0 <= y < self.img_h:
                h_val = int(self.h_proj[y])
                peak_pct = h_val / self.max_h * 100
                self.click_info_label.setText(
                    f"Y={y}, H-Proj value={h_val}, Peak={peak_pct:.1f}%"
                )
        else:
            # Clicked on horizontal projection area
            if 0 <= y < self.img_h:
                h_val = int(self.h_proj[y])
                peak_pct = h_val / self.max_h * 100
                self.click_info_label.setText(
                    f"H-Projection: Y={y}, Value={h_val}, Peak={peak_pct:.1f}%"
                )

    def _handle_v_proj_click(self, x, y):
        """Handle click on vertical projection view."""
        img_w = self.img_w
        h_vis_width = 200
        rows_vis_width = self.img_w
        v_vis_width = 200

        total_width_before_v = img_w + h_vis_width + rows_vis_width

        if x < img_w:
            # Clicked on original image
            if 0 <= y < self.img_h:
                h_val = int(self.h_proj[y])
                peak_pct = h_val / self.max_h * 100
                self.click_info_label.setText(
                    f"Image: Y={y}, H-Proj value={h_val}, Peak={peak_pct:.1f}%"
                )
        elif x < img_w + h_vis_width:
            # Clicked on horizontal projection
            if 0 <= y < self.img_h:
                h_val = int(self.h_proj[y])
                peak_pct = h_val / self.max_h * 100
                self.click_info_label.setText(
                    f"H-Projection: Y={y}, Value={h_val}, Peak={peak_pct:.1f}%"
                )
        elif x < total_width_before_v:
            # Clicked on rows panel
            # Find which row
            current_y = 0
            for row_idx, (y_start, y_end) in enumerate(self.image_rows):
                row_height = y_end - y_start
                if current_y <= y < current_y + row_height:
                    self.click_info_label.setText(
                        f"Row {row_idx}: Y={y_start}-{y_end}, Height={row_height}px"
                    )
                    return
                current_y += row_height
            self.click_info_label.setText(f"Rows panel: Y={y}")
        elif x < total_width_before_v + v_vis_width:
            # Clicked on vertical projection
            # Map y to find which row
            current_y = 0
            for row_idx, (y_start, y_end) in enumerate(self.image_rows):
                row_height = y_end - y_start
                if current_y <= y < current_y + row_height:
                    # Within this row's vertical projection
                    row_binary = self.binary[y_start:y_end, :]
                    v_proj = vertical_projection(row_binary)
                    max_v = np.max(v_proj) if np.max(v_proj) > 0 else 1
                    # Map x to projection index
                    proj_x = int((x - total_width_before_v) * len(v_proj) / v_vis_width)
                    if 0 <= proj_x < len(v_proj):
                        v_val = int(v_proj[proj_x])
                        peak_pct = v_val / max_v * 100
                        self.click_info_label.setText(
                            f"Row {row_idx}: X={proj_x}, V-Proj value={v_val}, Peak={peak_pct:.1f}%"
                        )
                    return
                current_y += row_height

    def _show_initial_params(self):
        """Start directly with horizontal projection step (no initial dialog)."""
        # Set default values
        self.initial_h_peak = 30.0
        self.initial_v_peak = 30.0

        # Start step 1: Horizontal projection directly
        self._start_h_projection_step()

    def _start_h_projection_step(self):
        """Start horizontal projection step."""
        self.current_step = 1
        self.step_label.setText(_("Step 1: Adjust Horizontal Peak Threshold"))
        self.h_threshold_group.show()
        self.h_threshold_spin.setValue(self.initial_h_peak)
        self._update_h_preview()

    def _update_h_preview(self):
        """Update horizontal projection preview with current threshold."""
        threshold_pct = self.h_threshold_spin.value()
        h_threshold = self.max_h * (threshold_pct / 100.0)

        # Create visualization (WHITE background, BLACK bars)
        h_vis_width = 200
        h_vis = np.full((self.img_h, h_vis_width), 255, dtype=np.uint8)  # White background

        # Draw horizontal projection (BLACK bars represent projection values)
        print(self.h_proj)
        for y, val in enumerate(self.h_proj):
            bar_len = int((val / self.max_h) * (h_vis_width - 10))
            if bar_len > 0:
                cv2.line(h_vis, (0, y), (bar_len, y), 0, 1)  # Black (0) = projection value

        # Draw threshold line (vertical RED line)
        thresh_x = int(threshold_pct / 100.0 * (h_vis_width - 10))
        cv2.line(h_vis, (thresh_x, 0), (thresh_x, self.img_h - 1), 0, 2)  # Black line at threshold position

        # Find and preview detected rows (continuous regions ABOVE threshold)
        self.temp_rows = []
        in_region = False
        region_start = 0

        for y, val in enumerate(self.h_proj):
            if val >= h_threshold and not in_region:
                in_region = True
                region_start = y
            elif val < h_threshold and in_region:
                in_region = False
                if y - region_start >= 5:
                    self.temp_rows.append((region_start, y))

        if in_region and self.img_h - region_start >= 5:
            self.temp_rows.append((region_start, self.img_h))

        # Combine: Original | H-Projection
        total_width = self.img_w + h_vis_width
        combined = np.zeros((self.img_h, total_width, 3), dtype=np.uint8)
        combined[:] = (200, 200, 200)  # Gray background

        # Original image with row boxes
        if len(self.original_image.shape) == 2:
            img_bgr = cv2.cvtColor(self.original_image, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = self.original_image.copy()

        # Draw rectangles on original image to mark detected rows
        for y_start, y_end in self.temp_rows:
            cv2.rectangle(img_bgr, (0, y_start), (self.img_w - 1, y_end), (0, 255, 0), 2)

        combined[0:self.img_h, 0:self.img_w] = img_bgr

        # H-Projection
        combined[0:self.img_h, self.img_w:, 0] = h_vis
        combined[0:self.img_h, self.img_w:, 1] = h_vis
        combined[0:self.img_h, self.img_w:, 2] = h_vis

        # Mark detected rows on H-Projection (highlight the region)
        for y_start, y_end in self.temp_rows:
            # Highlight the row region
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 0] = 100
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 1] = 255
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 2] = 100

        # Separator
        cv2.line(combined, (self.img_w, 0), (self.img_w, self.img_h - 1), (0, 0, 0), 2)

        # Labels
        cv2.putText(combined, "Image", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, f"H-Proj ({len(self.temp_rows)} rows)", (self.img_w + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        self._display_image(combined)
        self.info_label.setText(_("Adjust horizontal threshold to detect rows. Current: {count} rows detected").format(
            count=len(self.temp_rows)))

    def _confirm_h_threshold(self):
        """Confirm horizontal threshold and show detected rows."""
        self.image_rows = self.temp_rows.copy()
        self.h_threshold_group.hide()

        if len(self.image_rows) == 0:
            QMessageBox.warning(self, _("Warning"), _("No rows detected. Please adjust threshold."))
            self.h_threshold_group.show()
            return

        # Step 2: Show rows and prepare for vertical projection
        self.current_step = 2
        self.step_label.setText(_("Step 2: Detected Rows"))
        self._show_detected_rows()

        # After a short delay, start vertical projection step
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(500, self._start_v_projection_step)

    def _show_detected_rows(self):
        """Show original + H-projection + detected rows."""
        h_vis_width = 200
        rows_vis_width = self.img_w

        # Create row visualization (extracted rows stacked with borders)
        row_vis = np.zeros((self.img_h, rows_vis_width, 3), dtype=np.uint8)
        row_vis[:] = (200, 200, 200)  # Gray background

        current_y = 0
        self.row_y_mappings = []  # Maps display Y to actual Y

        for row_idx, (y_start, y_end) in enumerate(self.image_rows):
            row_height = y_end - y_start
            row_img = self.original_image[y_start:y_end, :]

            if current_y + row_height <= self.img_h:
                # Draw border rectangle (black)
                border = 2
                cv2.rectangle(row_vis,
                             (0, current_y),
                             (rows_vis_width - 1, current_y + row_height - 1),
                             (0, 0, 0), border)

                # Copy row image inside border
                if len(row_img.shape) == 2:
                    row_vis[current_y + border:current_y + row_height - border,
                            border:rows_vis_width - border, 0] = row_img[border:row_height - border, border:rows_vis_width - border] if row_height > 2*border and rows_vis_width > 2*border else row_img
                    row_vis[current_y + border:current_y + row_height - border,
                            border:rows_vis_width - border, 1] = row_img[border:row_height - border, border:rows_vis_width - border] if row_height > 2*border and rows_vis_width > 2*border else row_img
                    row_vis[current_y + border:current_y + row_height - border,
                            border:rows_vis_width - border, 2] = row_img[border:row_height - border, border:rows_vis_width - border] if row_height > 2*border and rows_vis_width > 2*border else row_img
                else:
                    row_vis[current_y + border:current_y + row_height - border,
                            border:rows_vis_width - border] = row_img[border:row_height - border, border:rows_vis_width - border] if row_height > 2*border and rows_vis_width > 2*border else row_img

                self.row_y_mappings.append((current_y, y_start, row_height))
                current_y += row_height

        # Combine all three
        total_width = self.img_w + h_vis_width + rows_vis_width
        combined = np.zeros((self.img_h, total_width, 3), dtype=np.uint8)
        combined[:] = (200, 200, 200)  # Gray background

        # Original image with row boxes
        if len(self.original_image.shape) == 2:
            img_bgr = cv2.cvtColor(self.original_image, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = self.original_image.copy()

        # Draw rectangles on original image to mark detected rows (green boxes)
        for y_start, y_end in self.image_rows:
            cv2.rectangle(img_bgr, (0, y_start), (self.img_w - 1, y_end), (0, 255, 0), 2)

        combined[0:self.img_h, 0:self.img_w] = img_bgr

        # H-Projection (WHITE background, BLACK bars)
        h_vis = np.full((self.img_h, h_vis_width), 255, dtype=np.uint8)  # White background
        for y, val in enumerate(self.h_proj):
            bar_len = int((val / self.max_h) * (h_vis_width - 10))
            if bar_len > 0:
                cv2.line(h_vis, (0, y), (bar_len, y), 0, 1)  # Black = projection value

        # Mark detected rows on H-Projection (green highlights)
        for y_start, y_end in self.image_rows:
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 0] = 100
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 1] = 255
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 2] = 100

        combined[0:self.img_h, self.img_w:self.img_w + h_vis_width, 0] = h_vis
        combined[0:self.img_h, self.img_w:self.img_w + h_vis_width, 1] = h_vis
        combined[0:self.img_h, self.img_w:self.img_w + h_vis_width, 2] = h_vis

        # Row visualization
        combined[0:self.img_h, self.img_w + h_vis_width:] = row_vis

        # Separators
        cv2.line(combined, (self.img_w, 0), (self.img_w, self.img_h - 1), (0, 0, 0), 2)
        cv2.line(combined, (self.img_w + h_vis_width, 0), (self.img_w + h_vis_width, self.img_h - 1), (0, 0, 0), 2)

        # Labels
        cv2.putText(combined, "Image", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "H-Proj", (self.img_w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, f"Detected Rows ({len(self.image_rows)})", (self.img_w + h_vis_width + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        self._display_image(combined)
        self.info_label.setText(_("Detected {count} rows. Preparing vertical projection...").format(
            count=len(self.image_rows)))

    def _start_v_projection_step(self):
        """Start vertical projection step for each row."""
        self.current_step = 3
        self.step_label.setText(_("Step 3: Adjust Vertical Peak Threshold"))
        self.v_threshold_group.show()
        self.v_threshold_spin.setValue(self.initial_v_peak)
        self._update_v_preview()

    def _update_v_preview(self):
        """Update vertical projection preview for all rows."""
        threshold_pct = self.v_threshold_spin.value()

        h_vis_width = 200
        rows_vis_width = self.img_w
        v_vis_width = 200

        # Create visualization with vertical projections
        total_width = self.img_w + h_vis_width + rows_vis_width + v_vis_width
        combined = np.zeros((self.img_h, total_width, 3), dtype=np.uint8)
        combined[:] = (200, 200, 200)  # Gray background

        # Original image with row boxes
        if len(self.original_image.shape) == 2:
            img_bgr = cv2.cvtColor(self.original_image, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = self.original_image.copy()

        # Draw rectangles on original image to mark detected rows (green boxes)
        for y_start, y_end in self.image_rows:
            cv2.rectangle(img_bgr, (0, y_start), (self.img_w - 1, y_end), (0, 255, 0), 2)

        combined[0:self.img_h, 0:self.img_w] = img_bgr

        # H-Projection (WHITE background, BLACK bars)
        h_vis = np.full((self.img_h, h_vis_width), 255, dtype=np.uint8)  # White background
        for y, val in enumerate(self.h_proj):
            bar_len = int((val / self.max_h) * (h_vis_width - 10))
            if bar_len > 0:
                cv2.line(h_vis, (0, y), (bar_len, y), 0, 1)  # Black = projection value

        # Mark detected rows on H-Projection (green highlights)
        for y_start, y_end in self.image_rows:
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 0] = 100
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 1] = 255
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 2] = 100

        combined[0:self.img_h, self.img_w:self.img_w + h_vis_width, 0] = h_vis
        combined[0:self.img_h, self.img_w:self.img_w + h_vis_width, 1] = h_vis
        combined[0:self.img_h, self.img_w:self.img_w + h_vis_width, 2] = h_vis

        # Rows visualization + V-Projection
        current_y = 0
        self.temp_regions = []

        for row_idx, (y_start, y_end) in enumerate(self.image_rows):
            row_height = y_end - y_start
            row_binary = self.binary[y_start:y_end, :]
            row_img = self.original_image[y_start:y_end, :]

            # Draw row in middle panel with border
            if current_y + row_height <= self.img_h:
                # Draw border
                border = 2
                cv2.rectangle(combined,
                             (self.img_w + h_vis_width, current_y),
                             (self.img_w + h_vis_width + rows_vis_width - 1, current_y + row_height - 1),
                             (0, 0, 0), border)

                # Copy row image inside border
                if len(row_img.shape) == 2:
                    combined[current_y + border:current_y + row_height - border,
                             self.img_w + h_vis_width + border:self.img_w + h_vis_width + rows_vis_width - border, 0] = row_img[border:row_height - border, border:rows_vis_width - border] if row_height > 2*border and rows_vis_width > 2*border else row_img
                    combined[current_y + border:current_y + row_height - border,
                             self.img_w + h_vis_width + border:self.img_w + h_vis_width + rows_vis_width - border, 1] = row_img[border:row_height - border, border:rows_vis_width - border] if row_height > 2*border and rows_vis_width > 2*border else row_img
                    combined[current_y + border:current_y + row_height - border,
                             self.img_w + h_vis_width + border:self.img_w + h_vis_width + rows_vis_width - border, 2] = row_img[border:row_height - border, border:rows_vis_width - border] if row_height > 2*border and rows_vis_width > 2*border else row_img
                else:
                    combined[current_y + border:current_y + row_height - border,
                             self.img_w + h_vis_width + border:self.img_w + h_vis_width + rows_vis_width - border] = row_img[border:row_height - border, border:rows_vis_width - border] if row_height > 2*border and rows_vis_width > 2*border else row_img

            # Vertical projection for this row
            v_proj = vertical_projection(row_binary)
            max_v = np.max(v_proj) if np.max(v_proj) > 0 else 1
            v_threshold = max_v * (threshold_pct / 100.0)

            # Draw V-Projection (WHITE background, BLACK bars)
            v_vis = np.full((row_height, v_vis_width), 255, dtype=np.uint8)  # White background
            proj_len = len(v_proj)
            for x, val in enumerate(v_proj):
                # Scale x to fit in v_vis_width
                vis_x = int(x * v_vis_width / proj_len) if proj_len > 0 else 0
                bar_len = int((val / max_v) * (row_height - 5))
                if bar_len > 0 and vis_x < v_vis_width:
                    y_bottom = row_height - 1
                    y_top = max(0, row_height - 1 - bar_len)
                    cv2.line(v_vis, (vis_x, y_bottom), (vis_x, y_top), 0, 1)  # Black = projection value

            # Draw threshold line (horizontal black line)
            thresh_y = int(row_height * (1 - threshold_pct / 100.0))
            cv2.line(v_vis, (0, thresh_y), (v_vis_width - 1, thresh_y), 0, 2)  # Black threshold line

            # Detect regions (continuous areas ABOVE threshold in projection)
            in_region = False
            region_start = 0
            row_regions = []

            for x, val in enumerate(v_proj):
                if val >= v_threshold and not in_region:
                    in_region = True
                    region_start = x
                elif val < v_threshold and in_region:
                    in_region = False
                    if x - region_start >= 5:
                        row_regions.append((region_start, x - region_start))

            if in_region and self.img_w - region_start >= 5:
                row_regions.append((region_start, self.img_w - region_start))

            # Mark detected regions on V-Projection (scale x coordinates)
            for rx, rw in row_regions:
                vis_rx = int(rx * v_vis_width / proj_len) if proj_len > 0 else 0
                vis_rw = int(rw * v_vis_width / proj_len) if proj_len > 0 else 0
                mid_x = vis_rx + vis_rw // 2
                # Mark middle of region with horizontal line (BLACK on WHITE background)
                cv2.line(v_vis, (mid_x, row_height - 20), (mid_x, row_height - 1), 0, 2)
                # Draw vertical boundary lines (BLACK)
                cv2.line(v_vis, (vis_rx, 0), (vis_rx, 20), 0, 1)
                cv2.line(v_vis, (vis_rx + vis_rw, 0), (vis_rx + vis_rw, 20), 0, 1)

            # Store regions with actual Y coordinates
            for rx, rw in row_regions:
                self.temp_regions.append((rx, y_start, rw, row_height))

            # Draw vertical projection (just copy directly, shapes match)
            if current_y + row_height <= self.img_h:
                combined[current_y:current_y + row_height,
                         self.img_w + h_vis_width + rows_vis_width:, 0] = v_vis
                combined[current_y:current_y + row_height,
                         self.img_w + h_vis_width + rows_vis_width:, 1] = v_vis
                combined[current_y:current_y + row_height,
                         self.img_w + h_vis_width + rows_vis_width:, 2] = v_vis

            current_y += row_height

        # Draw separators
        cv2.line(combined, (self.img_w, 0), (self.img_w, self.img_h - 1), (0, 0, 0), 2)
        cv2.line(combined, (self.img_w + h_vis_width, 0), (self.img_w + h_vis_width, self.img_h - 1), (0, 0, 0), 2)
        cv2.line(combined, (self.img_w + h_vis_width + rows_vis_width, 0),
                (self.img_w + h_vis_width + rows_vis_width, self.img_h - 1), (0, 0, 0), 2)

        # Labels
        cv2.putText(combined, "Image", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "H-Proj", (self.img_w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "Rows", (self.img_w + h_vis_width + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, f"V-Proj ({len(self.temp_regions)} regions)",
                   (self.img_w + h_vis_width + rows_vis_width + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        self._display_image(combined)
        self.info_label.setText(
            _("Adjust vertical threshold. Current: {regions} regions detected").format(
                regions=len(self.temp_regions)))

    def _confirm_v_threshold(self):
        """Confirm vertical threshold and show final result."""
        self.detected_regions = self.temp_regions.copy()
        self.v_threshold_group.hide()

        if len(self.detected_regions) == 0:
            QMessageBox.warning(self, _("Warning"), _("No regions detected. Please adjust threshold."))
            self.v_threshold_group.show()
            return

        self.current_step = 4
        self.step_label.setText(_("Step 4: Final Result"))
        self._show_final_result()
        self.btn_finish.setEnabled(True)

    def _show_final_result(self):
        """Show final result with boxes drawn."""
        h_vis_width = 200
        rows_vis_width = self.img_w
        v_vis_width = 200

        total_width = self.img_w + h_vis_width + rows_vis_width + v_vis_width
        combined = np.zeros((self.img_h, total_width, 3), dtype=np.uint8)
        combined[:] = (200, 200, 200)  # Gray background

        # Original with boxes
        if len(self.original_image.shape) == 2:
            img_bgr = cv2.cvtColor(self.original_image, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = self.original_image.copy()

        # Draw green boxes
        for x, y, w, h in self.detected_regions:
            cv2.rectangle(img_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)

        combined[0:self.img_h, 0:self.img_w] = img_bgr

        # H-Projection (WHITE background, BLACK bars)
        h_vis = np.full((self.img_h, h_vis_width), 255, dtype=np.uint8)  # White background
        for y, val in enumerate(self.h_proj):
            bar_len = int((val / self.max_h) * (h_vis_width - 10))
            if bar_len > 0:
                cv2.line(h_vis, (0, y), (bar_len, y), 0, 1)  # Black = projection value

        # Mark detected rows on H-Projection (green highlights)
        for y_start, y_end in self.image_rows:
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 0] = 100
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 1] = 255
            combined[y_start:y_end, self.img_w + h_vis_width - 20:self.img_w + h_vis_width, 2] = 100

        combined[0:self.img_h, self.img_w:self.img_w + h_vis_width, 0] = h_vis
        combined[0:self.img_h, self.img_w:self.img_w + h_vis_width, 1] = h_vis
        combined[0:self.img_h, self.img_w:self.img_w + h_vis_width, 2] = h_vis

        # Rows with boxes
        current_y = 0
        for row_idx, (y_start, y_end) in enumerate(self.image_rows):
            row_height = y_end - y_start
            row_img = self.original_image[y_start:y_end, :].copy()

            if len(row_img.shape) == 2:
                row_bgr = cv2.cvtColor(row_img, cv2.COLOR_GRAY2BGR)
            else:
                row_bgr = row_img.copy()

            # Draw boxes for this row's regions
            for x, ry, w, h in self.detected_regions:
                if ry == y_start:  # Region belongs to this row
                    cv2.rectangle(row_bgr, (x, 0), (x + w, row_height), (0, 255, 0), 2)

            # Draw row with border
            border = 2
            if current_y + row_height <= self.img_h:
                # Draw border
                cv2.rectangle(combined,
                             (self.img_w + h_vis_width, current_y),
                             (self.img_w + h_vis_width + rows_vis_width - 1, current_y + row_height - 1),
                             (0, 0, 0), border)

                # Copy image inside border
                combined[current_y + border:current_y + row_height - border,
                         self.img_w + h_vis_width + border:self.img_w + h_vis_width + rows_vis_width - border] = row_bgr[border:row_height - border, border:rows_vis_width - border] if row_height > 2*border and rows_vis_width > 2*border else row_bgr

            # V-Projection
            row_binary = self.binary[y_start:y_end, :]
            v_proj = vertical_projection(row_binary)
            max_v = np.max(v_proj) if np.max(v_proj) > 0 else 1
            proj_len = len(v_proj)

            v_vis = np.full((row_height, v_vis_width), 255, dtype=np.uint8)  # White background
            for x, val in enumerate(v_proj):
                vis_x = int(x * v_vis_width / proj_len) if proj_len > 0 else 0
                bar_len = int((val / max_v) * (row_height - 5))
                if bar_len > 0 and vis_x < v_vis_width:
                    y_bottom = row_height - 1
                    y_top = max(0, row_height - 1 - bar_len)
                    cv2.line(v_vis, (vis_x, y_bottom), (vis_x, y_top), 0, 1)  # Black = projection value

            # Mark detected regions (red markers)
            for x, ry, w, h in self.detected_regions:
                if ry == y_start:
                    vis_mid_x = int((x + w // 2) * v_vis_width / proj_len) if proj_len > 0 else 0
                    cv2.line(v_vis, (vis_mid_x, row_height - 20), (vis_mid_x, row_height - 1), 0, 2)  # Black marker

            if current_y + row_height <= self.img_h:
                combined[current_y:current_y + row_height,
                         self.img_w + h_vis_width + rows_vis_width:, 0] = v_vis
                combined[current_y:current_y + row_height,
                         self.img_w + h_vis_width + rows_vis_width:, 1] = v_vis
                combined[current_y:current_y + row_height,
                         self.img_w + h_vis_width + rows_vis_width:, 2] = v_vis

            current_y += row_height

        # Separators
        cv2.line(combined, (self.img_w, 0), (self.img_w, self.img_h - 1), (0, 0, 0), 2)
        cv2.line(combined, (self.img_w + h_vis_width, 0), (self.img_w + h_vis_width, self.img_h - 1), (0, 0, 0), 2)
        cv2.line(combined, (self.img_w + h_vis_width + rows_vis_width, 0),
                (self.img_w + h_vis_width + rows_vis_width, self.img_h - 1), (0, 0, 0), 2)

        # Labels
        cv2.putText(combined, "Image (with boxes)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "H-Proj", (self.img_w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "Rows (with boxes)", (self.img_w + h_vis_width + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combined, "V-Proj", (self.img_w + h_vis_width + rows_vis_width + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        self._display_image(combined)
        self.info_label.setText(
            _("Final result: {rows} rows, {regions} regions detected").format(
                rows=len(self.image_rows), regions=len(self.detected_regions)))

    def _display_image(self, image: np.ndarray):
        """Display image in scroll area."""
        height, width = image.shape[:2]
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        q_image = QImage(rgb_image.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        self.image_label.setPixmap(pixmap)
        self.image_label.setFixedSize(width, height)

    def _reset(self):
        """Reset to initial state."""
        self.image_rows = []
        self.detected_regions = []
        self.h_threshold_group.hide()
        self.v_threshold_group.hide()
        self.btn_finish.setEnabled(False)
        self._show_initial_params()

    def _finish(self):
        """Finish and add result to history."""
        self.accept()

    def get_result(self) -> tuple:
        """Return (image_with_boxes, rows, regions)."""
        # Create final image with boxes
        if len(self.original_image.shape) == 2:
            result = cv2.cvtColor(self.original_image, cv2.COLOR_GRAY2BGR)
        else:
            result = self.original_image.copy()

        for x, y, w, h in self.detected_regions:
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)

        return result, self.image_rows, self.detected_regions
