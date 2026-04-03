"""
Custom Projection Dialog for interactive projection analysis.
Supports horizontal and vertical projections with peak threshold adjustment.
"""
import numpy as np
import cv2
from typing import Optional, List, Tuple, Callable

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QDoubleSpinBox, QComboBox, QFrame, QScrollArea,
    QWidget, QSizePolicy, QGridLayout, QGroupBox, QMessageBox
)
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QPen
from PyQt6.QtCore import Qt, QSize, pyqtSignal

from translations.i18n import _, t


class ProjectionViewWidget(QWidget):
    """Widget for displaying image with projection visualization."""

    # Signals
    image_clicked = pyqtSignal(int, int)  # x, y coordinates in image

    def __init__(self, parent=None):
        super().__init__(parent)
        self._original_image: Optional[np.ndarray] = None
        self._display_image: Optional[np.ndarray] = None
        self._scale_factor = 1.0
        self._min_scale = 0.1
        self._max_scale = 10.0

        # Projection data
        self._projection_data: Optional[np.ndarray] = None
        self._projection_type = "horizontal"  # "horizontal" or "vertical"
        self._peak_threshold = 30.0
        self._peak_positions: List[int] = []

        # Secondary projection (for the region between two lines)
        self._secondary_projection: Optional[np.ndarray] = None
        self._secondary_type = "vertical"  # opposite of primary
        self._secondary_peak_threshold = 30.0
        self._secondary_peak_positions: List[int] = []

        # Border offset for secondary projection
        self._border_offset = 0

        # Region selection for secondary projection
        self._selected_region: Optional[Tuple[int, int]] = None  # (start, end)

        self._setup_ui()

    def _setup_ui(self):
        """Setup the UI."""
        self.setStyleSheet("background-color: #808080;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Scroll area
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: #808080;
                border: none;
            }
        """)

        # Container for centering
        self.container = QWidget()
        self.container.setStyleSheet("background-color: #808080;")
        self.container_layout = QHBoxLayout(self.container)
        self.container_layout.setContentsMargins(0, 0, 0, 0)

        # Image label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("""
            QLabel {
                background-color: #808080;
                color: #888888;
                font-size: 14px;
            }
        """)
        self.image_label.setText(_("No image loaded"))
        self.image_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.container_layout.addWidget(self.image_label)
        self.scroll_area.setWidget(self.container)
        layout.addWidget(self.scroll_area)

        # Enable mouse tracking
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self._on_mouse_press

    def set_image(self, image: np.ndarray):
        """Set the image to display."""
        if image is None:
            return
        self._original_image = image.copy()
        self._update_display()
        self.image_label.setText("")

    def set_projection_data(self, projection: np.ndarray, proj_type: str):
        """Set the primary projection data."""
        self._projection_data = projection.copy() if projection is not None else None
        self._projection_type = proj_type
        self._update_display()

    def set_peak_threshold(self, threshold: float):
        """Set the peak threshold and update display."""
        self._peak_threshold = threshold
        self._calculate_peak_positions()
        self._update_display()

    def set_secondary_projection(self, projection: np.ndarray, proj_type: str):
        """Set the secondary projection data."""
        self._secondary_projection = projection.copy() if projection is not None else None
        self._secondary_type = proj_type
        self._update_display()

    def set_secondary_peak_threshold(self, threshold: float):
        """Set the secondary peak threshold."""
        self._secondary_peak_threshold = threshold
        self._calculate_secondary_peak_positions()
        self._update_display()

    def set_border_offset(self, offset: int):
        """Set the border offset for secondary projection."""
        self._border_offset = offset
        self._update_display()

    def set_selected_region(self, region: Optional[Tuple[int, int]]):
        """Set the selected region for secondary projection."""
        self._selected_region = region
        self._update_display()

    def _calculate_peak_positions(self):
        """Calculate peak positions based on threshold."""
        self._peak_positions = []
        if self._projection_data is None or len(self._projection_data) == 0:
            return

        max_val = np.max(self._projection_data)
        if max_val <= 0:
            return

        threshold_val = max_val * self._peak_threshold / 100.0

        # Find positions above threshold
        above_threshold = self._projection_data >= threshold_val
        in_peak = False
        peak_start = 0

        for i, is_above in enumerate(above_threshold):
            if is_above and not in_peak:
                in_peak = True
                peak_start = i
            elif not is_above and in_peak:
                in_peak = False
                peak_center = (peak_start + i - 1) // 2
                self._peak_positions.append(peak_center)

        if in_peak:
            peak_center = (peak_start + len(above_threshold) - 1) // 2
            self._peak_positions.append(peak_center)

    def _calculate_secondary_peak_positions(self):
        """Calculate secondary peak positions."""
        self._secondary_peak_positions = []
        if self._secondary_projection is None or len(self._secondary_projection) == 0:
            return

        max_val = np.max(self._secondary_projection)
        if max_val <= 0:
            return

        threshold_val = max_val * self._secondary_peak_threshold / 100.0
        above_threshold = self._secondary_projection >= threshold_val
        in_peak = False
        peak_start = 0

        for i, is_above in enumerate(above_threshold):
            if is_above and not in_peak:
                in_peak = True
                peak_start = i
            elif not is_above and in_peak:
                in_peak = False
                peak_center = (peak_start + i - 1) // 2
                self._secondary_peak_positions.append(peak_center)

        if in_peak:
            peak_center = (peak_start + len(above_threshold) - 1) // 2
            self._secondary_peak_positions.append(peak_center)

    def _update_display(self):
        """Update the displayed image with projections."""
        if self._original_image is None:
            return

        # Create display image
        self._display_image = self._original_image.copy()

        # Draw green lines for peak positions
        self._draw_projection_lines()

        # Convert to pixmap
        self._convert_to_pixmap()

    def _draw_projection_lines(self):
        """Draw projection lines on the image."""
        if self._display_image is None:
            return

        img_h, img_w = self._display_image.shape[:2]

        # Draw primary projection lines (green)
        for pos in self._peak_positions:
            if self._projection_type == "horizontal":
                cv2.line(self._display_image, (0, pos), (img_w, pos), (0, 255, 0), 2)
            else:
                cv2.line(self._display_image, (pos, 0), (pos, img_h), (0, 255, 0), 2)

        # Draw secondary projection lines (blue) if region selected
        if self._selected_region is not None and self._secondary_peak_positions:
            region_start, region_end = self._selected_region

            # Apply border offset
            offset = self._border_offset
            if self._projection_type == "horizontal":
                # Vertical projection on horizontal region
                y1 = max(0, region_start - offset)
                y2 = min(img_h, region_end + offset)
                for pos in self._secondary_peak_positions:
                    cv2.line(self._display_image, (pos, y1), (pos, y2), (255, 0, 0), 2)
            else:
                # Horizontal projection on vertical region
                x1 = max(0, region_start - offset)
                x2 = min(img_w, region_end + offset)
                for pos in self._secondary_peak_positions:
                    cv2.line(self._display_image, (x1, pos), (x2, pos), (255, 0, 0), 2)

    def _convert_to_pixmap(self):
        """Convert OpenCV image to QPixmap and display."""
        if self._display_image is None:
            return

        image = self._display_image
        if not image.flags['C_CONTIGUOUS']:
            image = np.ascontiguousarray(image)

        if len(image.shape) == 2:
            height, width = image.shape
            bytes_per_line = width
            q_image = QImage(image.data, width, height, bytes_per_line,
                           QImage.Format.Format_Grayscale8)
        else:
            height, width, channels = image.shape
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if not rgb_image.flags['C_CONTIGUOUS']:
                rgb_image = np.ascontiguousarray(rgb_image)
            bytes_per_line = channels * width
            q_image = QImage(rgb_image.data, width, height, bytes_per_line,
                           QImage.Format.Format_RGB888)

        pixmap = QPixmap.fromImage(q_image)

        # Scale
        scaled_size = QSize(
            int(pixmap.width() * self._scale_factor),
            int(pixmap.height() * self._scale_factor)
        )
        scaled_pixmap = pixmap.scaled(
            scaled_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.image_label.setPixmap(scaled_pixmap)
        self.image_label.setFixedSize(scaled_pixmap.size())

        # Update container size
        viewport_size = self.scroll_area.viewport().size()
        container_width = max(scaled_pixmap.width(), viewport_size.width())
        container_height = max(scaled_pixmap.height(), viewport_size.height())
        self.container.setFixedSize(container_width, container_height)

    def _on_mouse_press(self, event):
        """Handle mouse press on image."""
        if self._original_image is None:
            return

        pos = event.pos()
        label_width = self.image_label.width()
        label_height = self.image_label.height()

        # Get pixmap size
        pixmap = self.image_label.pixmap()
        if pixmap is None or pixmap.isNull():
            return

        pixmap_width = pixmap.width()
        pixmap_height = pixmap.height()

        # Calculate offset (centered)
        offset_x = (label_width - pixmap_width) // 2
        offset_y = (label_height - pixmap_height) // 2

        # Convert to image coordinates
        x = int((pos.x() - offset_x) / self._scale_factor)
        y = int((pos.y() - offset_y) / self._scale_factor)

        img_h, img_w = self._original_image.shape[:2]
        if 0 <= x < img_w and 0 <= y < img_h:
            self.image_clicked.emit(x, y)

    def zoom_in(self, factor: float = 1.25):
        """Zoom in."""
        if factor <= 0:
            return
        new_scale = self._scale_factor * factor
        if new_scale <= self._max_scale:
            self._scale_factor = new_scale
            self._update_display()

    def zoom_out(self, factor: float = 1.25):
        """Zoom out."""
        if factor <= 0:
            return
        new_scale = self._scale_factor / factor
        if new_scale >= self._min_scale:
            self._scale_factor = new_scale
            self._update_display()

    def reset_zoom(self):
        """Reset zoom."""
        self._scale_factor = 1.0
        self._update_display()

    def fit_to_window(self):
        """Fit image to window."""
        if self._original_image is None:
            return

        viewport_size = self.scroll_area.viewport().size()
        img_h, img_w = self._original_image.shape[:2]

        scale_w = viewport_size.width() / img_w
        scale_h = viewport_size.height() / img_h
        self._scale_factor = min(scale_w, scale_h) * 0.95
        self._update_display()

    def get_peak_positions(self) -> List[int]:
        """Get current peak positions."""
        return self._peak_positions.copy()

    def get_projection_type(self) -> str:
        """Get current projection type."""
        return self._projection_type


class ProjectionPanelWidget(QWidget):
    """Widget for displaying projection graph."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._projection_data: Optional[np.ndarray] = None
        self._peak_threshold = 30.0
        self._panel_width = 200
        self._panel_height = 400

        self.setMinimumWidth(150)
        self.setMinimumHeight(100)
        self.setStyleSheet("background-color: #2d2d2d; border: 1px solid #555;")

    def set_projection(self, projection: np.ndarray):
        """Set projection data."""
        self._projection_data = projection.copy() if projection is not None else None
        self.update()

    def set_peak_threshold(self, threshold: float):
        """Set peak threshold."""
        self._peak_threshold = threshold
        self.update()

    def paintEvent(self, event):
        """Paint the projection graph."""
        from PyQt6.QtGui import QPainter, QPen, QColor, QBrush

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Background
        painter.fillRect(self.rect(), QColor(45, 45, 45))

        if self._projection_data is None or len(self._projection_data) == 0:
            painter.setPen(QColor(200, 200, 200))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No projection data")
            return

        width = self.width()
        height = self.height()
        padding = 20

        data = self._projection_data
        max_val = np.max(data)
        if max_val <= 0:
            return

        # Calculate scaling
        graph_height = height - 2 * padding
        scale_x = (width - 2 * padding) / len(data)

        # Draw projection line
        painter.setPen(QPen(QColor(100, 200, 100), 1))
        points = []
        for i, val in enumerate(data):
            x = padding + int(i * scale_x)
            y = padding + graph_height - int((val / max_val) * graph_height)
            points.append((x, y))

        for i in range(len(points) - 1):
            painter.drawLine(points[i][0], points[i][1], points[i+1][0], points[i+1][1])

        # Draw threshold line (blue)
        threshold_val = max_val * self._peak_threshold / 100.0
        threshold_y = padding + graph_height - int((threshold_val / max_val) * graph_height)
        painter.setPen(QPen(QColor(100, 150, 255), 2, Qt.PenStyle.DashLine))
        painter.drawLine(padding, threshold_y, width - padding, threshold_y)

        # Draw labels
        painter.setPen(QColor(200, 200, 200))
        painter.drawText(5, 15, f"Peak: {self._peak_threshold:.0f}%")


class CustomProjectionDialog(QDialog):
    """Dialog for custom projection analysis."""

    def __init__(self, image: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Custom Projection"))
        self.setMinimumSize(1000, 700)

        self._original_image = image.copy()
        self._current_image = image.copy()

        # State
        self._projection_type = "horizontal"  # or "vertical"
        self._peak_threshold = 30.0
        self._border_offset = 0

        # Secondary projection state
        self._has_secondary_projection = False
        self._secondary_peak_threshold = 30.0
        self._selected_region: Optional[Tuple[int, int]] = None

        self._setup_ui()
        self._calculate_projection()

    def _setup_ui(self):
        """Setup the dialog UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # Top toolbar
        toolbar_layout = QHBoxLayout()

        # Projection type selector
        toolbar_layout.addWidget(QLabel(_("Projection Type:")))
        self.type_combo = QComboBox()
        self.type_combo.addItems([_("Horizontal"), _("Vertical")])
        self.type_combo.currentTextChanged.connect(self._on_type_changed)
        toolbar_layout.addWidget(self.type_combo)

        toolbar_layout.addSpacing(20)

        # Peak threshold
        toolbar_layout.addWidget(QLabel(_("Peak Threshold:")))
        self.peak_spin = QDoubleSpinBox()
        self.peak_spin.setRange(1, 100)
        self.peak_spin.setValue(self._peak_threshold)
        self.peak_spin.setSingleStep(5)
        self.peak_spin.setSuffix("%")
        self.peak_spin.valueChanged.connect(self._on_peak_changed)
        toolbar_layout.addWidget(self.peak_spin)

        toolbar_layout.addSpacing(20)

        # Border offset (initially hidden)
        self.border_label = QLabel(_("Border Offset:"))
        toolbar_layout.addWidget(self.border_label)
        self.border_spin = QSpinBox()
        self.border_spin.setRange(0, 500)
        self.border_spin.setValue(0)
        self.border_spin.setSingleStep(5)
        self.border_spin.setSuffix(" px")
        self.border_spin.valueChanged.connect(self._on_border_changed)
        toolbar_layout.addWidget(self.border_spin)
        self.border_label.setVisible(False)
        self.border_spin.setVisible(False)

        toolbar_layout.addStretch()

        # Secondary peak threshold (initially hidden)
        self.secondary_peak_label = QLabel(_("Secondary Peak:"))
        toolbar_layout.addWidget(self.secondary_peak_label)
        self.secondary_peak_spin = QDoubleSpinBox()
        self.secondary_peak_spin.setRange(1, 100)
        self.secondary_peak_spin.setValue(30)
        self.secondary_peak_spin.setSingleStep(5)
        self.secondary_peak_spin.setSuffix("%")
        self.secondary_peak_spin.valueChanged.connect(self._on_secondary_peak_changed)
        toolbar_layout.addWidget(self.secondary_peak_spin)
        self.secondary_peak_label.setVisible(False)
        self.secondary_peak_spin.setVisible(False)

        layout.addLayout(toolbar_layout)

        # Main content area
        content_layout = QHBoxLayout()

        # Image view
        self.image_view = ProjectionViewWidget()
        self.image_view.set_image(self._current_image)
        self.image_view.image_clicked.connect(self._on_image_clicked)
        content_layout.addWidget(self.image_view, stretch=3)

        # Projection panel
        self.projection_panel = ProjectionPanelWidget()
        content_layout.addWidget(self.projection_panel, stretch=1)

        layout.addLayout(content_layout, stretch=1)

        # Zoom controls
        zoom_layout = QHBoxLayout()

        self.zoom_in_btn = QPushButton(_("Zoom In"))
        self.zoom_in_btn.clicked.connect(self.image_view.zoom_in)
        zoom_layout.addWidget(self.zoom_in_btn)

        self.zoom_out_btn = QPushButton(_("Zoom Out"))
        self.zoom_out_btn.clicked.connect(self.image_view.zoom_out)
        zoom_layout.addWidget(self.zoom_out_btn)

        self.fit_btn = QPushButton(_("Fit to Window"))
        self.fit_btn.clicked.connect(self.image_view.fit_to_window)
        zoom_layout.addWidget(self.fit_btn)

        self.reset_zoom_btn = QPushButton(_("Reset Zoom"))
        self.reset_zoom_btn.clicked.connect(self.image_view.reset_zoom)
        zoom_layout.addWidget(self.reset_zoom_btn)

        zoom_layout.addStretch()

        # Reset and Close buttons
        self.reset_btn = QPushButton(_("Reset"))
        self.reset_btn.clicked.connect(self._reset)
        zoom_layout.addWidget(self.reset_btn)

        self.close_btn = QPushButton(_("Close"))
        self.close_btn.clicked.connect(self.reject)
        zoom_layout.addWidget(self.close_btn)

        layout.addLayout(zoom_layout)

        # Status label
        self.status_label = QLabel(_("Click on the image between two projection lines to perform secondary projection"))
        self.status_label.setStyleSheet("color: #666; font-size: 12px;")
        layout.addWidget(self.status_label)

    def _calculate_projection(self):
        """Calculate projection based on current settings."""
        gray = cv2.cvtColor(self._current_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        if self._projection_type == "horizontal":
            projection = np.sum(binary, axis=1)
        else:
            projection = np.sum(binary, axis=0)

        self._projection_data = projection
        self.image_view.set_projection_data(projection, self._projection_type)
        self.image_view.set_peak_threshold(self._peak_threshold)
        self.projection_panel.set_projection(projection)
        self.projection_panel.set_peak_threshold(self._peak_threshold)

    def _calculate_secondary_projection(self):
        """Calculate secondary projection for selected region."""
        if self._selected_region is None:
            return

        gray = cv2.cvtColor(self._current_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        start, end = self._selected_region
        offset = self._border_offset

        img_h, img_w = binary.shape[:2]

        if self._projection_type == "horizontal":
            # Secondary is vertical projection
            y1 = max(0, start - offset)
            y2 = min(img_h, end + offset)
            region = binary[y1:y2, :]
            projection = np.sum(region, axis=0)
            secondary_type = "vertical"
        else:
            # Secondary is horizontal projection
            x1 = max(0, start - offset)
            x2 = min(img_w, end + offset)
            region = binary[:, x1:x2]
            projection = np.sum(region, axis=1)
            secondary_type = "horizontal"

        self._secondary_projection_data = projection
        self.image_view.set_secondary_projection(projection, secondary_type)
        self.image_view.set_secondary_peak_threshold(self._secondary_peak_threshold)
        self.image_view.set_border_offset(self._border_offset)

    def _on_type_changed(self, text: str):
        """Handle projection type change."""
        self._projection_type = "horizontal" if text == _("Horizontal") else "vertical"
        self._reset_secondary_projection()
        self._calculate_projection()

    def _on_peak_changed(self, value: float):
        """Handle peak threshold change."""
        self._peak_threshold = value
        self.image_view.set_peak_threshold(value)
        self.projection_panel.set_peak_threshold(value)

    def _on_border_changed(self, value: int):
        """Handle border offset change."""
        self._border_offset = value
        self.image_view.set_border_offset(value)
        self._calculate_secondary_projection()

    def _on_secondary_peak_changed(self, value: float):
        """Handle secondary peak threshold change."""
        self._secondary_peak_threshold = value
        self.image_view.set_secondary_peak_threshold(value)

    def _on_image_clicked(self, x: int, y: int):
        """Handle image click."""
        peak_positions = self.image_view.get_peak_positions()

        if len(peak_positions) < 2:
            self.status_label.setText(_("Need at least 2 projection lines to select a region"))
            return

        # Find which region was clicked
        if self._projection_type == "horizontal":
            clicked_pos = y
        else:
            clicked_pos = x

        # Sort peak positions
        sorted_positions = sorted(peak_positions)

        # Find the region between two lines
        for i in range(len(sorted_positions) - 1):
            if sorted_positions[i] <= clicked_pos <= sorted_positions[i + 1]:
                self._selected_region = (sorted_positions[i], sorted_positions[i + 1])
                self._has_secondary_projection = True

                # Show secondary controls
                self.border_label.setVisible(True)
                self.border_spin.setVisible(True)
                self.secondary_peak_label.setVisible(True)
                self.secondary_peak_spin.setVisible(True)

                # Update status
                line_num = i + 1
                next_line_num = i + 2
                self.status_label.setText(
                    _("Selected region between lines {line_num} and {next_line_num}. Secondary projection enabled.").format(
                        line_num=line_num, next_line_num=next_line_num)
                )

                # Calculate secondary projection
                self.image_view.set_selected_region(self._selected_region)
                self._calculate_secondary_projection()
                return

        self.status_label.setText(_("Click between two projection lines to select a region"))

    def _reset_secondary_projection(self):
        """Reset secondary projection state."""
        self._has_secondary_projection = False
        self._selected_region = None
        self._secondary_projection_data = None

        self.border_label.setVisible(False)
        self.border_spin.setVisible(False)
        self.secondary_peak_label.setVisible(False)
        self.secondary_peak_spin.setVisible(False)

        self.image_view.set_selected_region(None)
        self.image_view.set_secondary_projection(None, "")

    def _reset(self):
        """Reset all settings."""
        self._projection_type = "horizontal"
        self.type_combo.setCurrentIndex(0)
        self._peak_threshold = 30.0
        self.peak_spin.setValue(30.0)
        self._border_offset = 0
        self.border_spin.setValue(0)
        self._secondary_peak_threshold = 30.0
        self.secondary_peak_spin.setValue(30.0)

        self._reset_secondary_projection()
        self._calculate_projection()

        self.status_label.setText(_("Reset to default settings"))


class CustomProjectionController:
    """Controller for custom projection operations."""

    def __init__(self):
        self._dialog: Optional[CustomProjectionDialog] = None

    def show_dialog(self, image: np.ndarray, parent=None) -> bool:
        """Show the custom projection dialog.

        Args:
            image: Input image
            parent: Parent widget

        Returns:
            True if dialog was accepted
        """
        if image is None:
            return False

        self._dialog = CustomProjectionDialog(image, parent)
        result = self._dialog.exec()
        return result == QDialog.DialogCode.Accepted

    def get_settings(self) -> dict:
        """Get current projection settings."""
        if self._dialog is None:
            return {}

        return {
            'projection_type': self._dialog._projection_type,
            'peak_threshold': self._dialog._peak_threshold,
            'has_secondary': self._dialog._has_secondary_projection,
            'secondary_peak_threshold': self._dialog._secondary_peak_threshold,
            'border_offset': self._dialog._border_offset,
            'selected_region': self._dialog._selected_region,
        }


# Convenience function to show dialog
def show_custom_projection_dialog(image: np.ndarray, parent=None) -> bool:
    """Show the custom projection dialog.

    Args:
        image: Input image
        parent: Parent widget

    Returns:
        True if dialog was accepted
    """
    controller = CustomProjectionController()
    return controller.show_dialog(image, parent)
