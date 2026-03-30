"""
Dialog for character-by-character OCR using projection-based detection.
Step 1: Show horizontal projection to detect lines
Step 2: Click a line to show vertical projection for character detection
Step 3: Click a character to recognize it
"""
from typing import List, Tuple, Optional
import numpy as np
import cv2

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QWidget, QMessageBox, QTextEdit,
    QGroupBox, QSpinBox, QDoubleSpinBox, QGridLayout, QSlider,
    QTabWidget, QSizePolicy, QSplitter, QFrame
)
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QCursor, QWheelEvent
from PyQt6.QtCore import Qt, QRect, QPoint, pyqtSignal, QSize

from translations.i18n import _
from core.image_processor import ImageProcessor


class ProjectionImageLabel(QLabel):
    """Label that can detect clicks on regions and support panning."""

    region_clicked = pyqtSignal(int)  # region index
    zoom_requested = pyqtSignal(float, QPoint)  # delta factor, mouse position
    pan_requested = pyqtSignal(QPoint)  # delta position for panning

    def __init__(self, parent=None):
        super().__init__(parent)
        self._regions: List[Tuple[int, int, int, int]] = []  # x, y, w, h
        self._scale_factor = 1.0
        self._image_offset = QPoint(0, 0)
        self._dragging = False
        self._last_drag_pos = None
        self._drag_start_time = None
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor))

    def set_regions(self, regions: List[Tuple[int, int, int, int]]):
        """Set the region bounding boxes."""
        self._regions = regions
        self.update()

    def set_scale_and_offset(self, scale: float, offset: QPoint):
        """Set the display scale and offset."""
        self._scale_factor = scale
        self._image_offset = offset

    def mousePressEvent(self, event):
        """Handle mouse press to detect region clicks or start dragging."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_drag_pos = event.pos()
            self._drag_start_time = event.timestamp()

    def mouseMoveEvent(self, event):
        """Handle mouse move for dragging/panning."""
        if self._dragging and self._last_drag_pos:
            delta = QPoint(self._last_drag_pos.x() - event.pos().x(),
                          self._last_drag_pos.y() - event.pos().y())
            self._last_drag_pos = event.pos()
            self.pan_requested.emit(delta)
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))

    def mouseReleaseEvent(self, event):
        """Handle mouse release to end dragging or trigger click."""
        if event.button() == Qt.MouseButton.LeftButton:
            if self._dragging:
                # Check if this was a click (short duration, minimal movement)
                drag_duration = event.timestamp() - self._drag_start_time if self._drag_start_time else 0

                if drag_duration < 500 and self._last_drag_pos:
                    # This was a click, check for region hit
                    click_pos = event.pos()
                    img_x = (click_pos.x() - self._image_offset.x()) / self._scale_factor
                    img_y = (click_pos.y() - self._image_offset.y()) / self._scale_factor

                    for idx, (x, y, w, h) in enumerate(self._regions):
                        if x <= img_x <= x + w and y <= img_y <= y + h:
                            self.region_clicked.emit(idx)
                            break

                self._dragging = False
                self._last_drag_pos = None
                self.setCursor(QCursor(Qt.CursorShape.CrossCursor))

    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel for zooming."""
        delta = event.angleDelta().y()
        factor = 1.1 if delta > 0 else 0.9
        self.zoom_requested.emit(factor, event.position().toPoint())


class ZoomableProjectionLabel(QLabel):
    """Label for projection visualization that supports zooming."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._original_pixmap: Optional[QPixmap] = None
        self._zoom_factor = 1.0

    def set_projection_pixmap(self, pixmap: QPixmap):
        """Store the original pixmap and apply current zoom."""
        self._original_pixmap = pixmap
        self._apply_zoom()

    def set_zoom(self, factor: float):
        """Set zoom factor."""
        self._zoom_factor = max(0.5, min(3.0, factor))
        self._apply_zoom()

    def _apply_zoom(self):
        """Apply zoom to the pixmap."""
        if self._original_pixmap and not self._original_pixmap.isNull():
            new_size = self._original_pixmap.size() * self._zoom_factor
            scaled = self._original_pixmap.scaled(
                new_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.setPixmap(scaled)
            self.setFixedSize(scaled.size())

    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel for zooming."""
        delta = event.angleDelta().y()
        if delta > 0:
            self.set_zoom(self._zoom_factor * 1.1)
        else:
            self.set_zoom(self._zoom_factor * 0.9)


class ClickableProjectionLabel(QLabel):
    """Label for projection visualization that shows value on click."""

    column_clicked = pyqtSignal(int, float)  # column index, value

    def __init__(self, parent=None):
        super().__init__(parent)
        self._projection_data: np.ndarray = np.array([])
        self._img_width: int = 0
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor))

    def set_projection_data(self, data: np.ndarray, img_width: int):
        """Store projection data for click lookup."""
        self._projection_data = data
        self._img_width = img_width

    def mousePressEvent(self, event):
        """Handle mouse press to detect column clicks."""
        if event.button() == Qt.MouseButton.LeftButton and len(self._projection_data) > 0:
            # Get click position in label coordinates
            click_x = event.pos().x()
            label_width = self.size().width()

            # Map click position to data index
            if self.pixmap() and not self.pixmap().isNull():
                # Account for pixmap scaling within the label
                pixmap_width = self.pixmap().width()
                pixmap_height = self.pixmap().height()
                label_height = self.size().height()

                # Calculate the offset where the pixmap is displayed (centered)
                offset_x = (label_width - pixmap_width) // 2
                offset_y = (label_height - pixmap_height) // 2

                # Check if click is within the pixmap area
                if offset_x <= click_x < offset_x + pixmap_width:
                    # Map to pixmap coordinates then to data index
                    pixmap_x = click_x - offset_x
                    data_idx = int(pixmap_x * len(self._projection_data) / pixmap_width)
                    data_idx = max(0, min(data_idx, len(self._projection_data) - 1))
                    value = self._projection_data[data_idx]
                    self.column_clicked.emit(data_idx, value)


class ClickableZoomableProjectionLabel(ZoomableProjectionLabel):
    """Label that supports both zooming and click detection."""

    column_clicked = pyqtSignal(int, float, int)  # column index, value, original image x coordinate

    def __init__(self, parent=None):
        super().__init__(parent)
        self._projection_data: np.ndarray = np.array([])
        self._img_width: int = 0
        self._original_pixmap_width: int = 0  # Store original pixmap width for coordinate mapping
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor))

    def set_projection_data(self, data: np.ndarray, img_width: int):
        """Store projection data for click lookup."""
        self._projection_data = data
        self._img_width = img_width

    def set_projection_pixmap(self, pixmap: QPixmap):
        """Store the original pixmap and apply current zoom."""
        self._original_pixmap_width = pixmap.width()
        super().set_projection_pixmap(pixmap)

    def mousePressEvent(self, event):
        """Handle mouse press to detect column clicks."""
        if event.button() == Qt.MouseButton.LeftButton and len(self._projection_data) > 0:
            # Get click position in label coordinates
            click_x = event.pos().x()
            label_width = self.size().width()

            # Map click position to data index
            if self.pixmap() and not self.pixmap().isNull() and self._original_pixmap_width > 0:
                # Account for pixmap scaling within the label
                display_pixmap_width = self.pixmap().width()

                # Calculate the offset where the pixmap is displayed (centered)
                offset_x = (label_width - display_pixmap_width) // 2

                # Check if click is within the pixmap area
                if offset_x <= click_x < offset_x + display_pixmap_width:
                    # Map to pixmap coordinates (in display pixmap)
                    display_x = click_x - offset_x
                    # Map display coordinate to original pixmap coordinate
                    original_x = int(display_x * self._original_pixmap_width / display_pixmap_width)
                    # Map to data index (column)
                    data_idx = int(original_x * len(self._projection_data) / self._original_pixmap_width)
                    data_idx = max(0, min(data_idx, len(self._projection_data) - 1))
                    value = self._projection_data[data_idx]

                    # Emit signal with original image x coordinate
                    self.column_clicked.emit(data_idx, value, data_idx)


class ClickableVProjectionLabel(ZoomableProjectionLabel):
    """Label for vertical projection visualization that shows value on click.
    Vertical projection displays horizontal projection data (row sums) horizontally.
    """

    row_clicked = pyqtSignal(int, float, int)  # row index, value, original image y coordinate

    def __init__(self, parent=None):
        super().__init__(parent)
        self._projection_data: np.ndarray = np.array([])
        self._img_height: int = 0
        self._original_pixmap_width: int = 0  # Store original pixmap width for coordinate mapping
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor))

    def set_projection_data(self, data: np.ndarray, img_height: int):
        """Store projection data for click lookup."""
        self._projection_data = data
        self._img_height = img_height

    def set_projection_pixmap(self, pixmap: QPixmap):
        """Store the original pixmap and apply current zoom."""
        self._original_pixmap_width = pixmap.width()
        super().set_projection_pixmap(pixmap)

    def mousePressEvent(self, event):
        """Handle mouse press to detect row clicks.
        Vertical projection: pixmap is (vis_width=150, img_height), data length is img_height.
        The projection bars are drawn horizontally per row, so click Y maps to data index (row/Y coordinate).
        """
        if event.button() == Qt.MouseButton.LeftButton and len(self._projection_data) > 0:
            # Get click position in label coordinates
            click_y = event.pos().y()
            label_height = self.size().height()

            # Map click position to data index
            if self.pixmap() and not self.pixmap().isNull():
                # Account for pixmap scaling within the label
                display_pixmap_height = self.pixmap().height()

                # Calculate the offset where the pixmap is displayed (centered)
                offset_y = (label_height - display_pixmap_height) // 2

                # Check if click is within the pixmap area
                if offset_y <= click_y < offset_y + display_pixmap_height:
                    # Map to pixmap coordinates (in display pixmap)
                    display_y = click_y - offset_y
                    # Map display Y coordinate to data index
                    # Vertical projection: Y spans 0 to pixmap_height, data spans 0 to img_height
                    data_idx = int(display_y * len(self._projection_data) / display_pixmap_height)
                    data_idx = max(0, min(data_idx, len(self._projection_data) - 1))
                    value = self._projection_data[data_idx]

                    # Emit signal with original image y coordinate (row index)
                    self.row_clicked.emit(data_idx, value, data_idx)


class CharacterRecognitionDialog(QDialog):
    """Dialog for detecting and recognizing individual characters."""

    def __init__(self, image: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Character Recognition"))
        self.setMinimumSize(1200, 900)

        self._original_image = image.copy()
        self._display_image = image.copy()
        self._character_boxes: List[Tuple[int, int, int, int]] = []
        self._line_boxes: List[Tuple[int, int, int, int]] = []  # x, y, w, h for each line
        self._table_boxes: List[Tuple[int, int, int, int]] = []  # Table regions for table detection
        self._table_lines: List[int] = []  # Table horizontal line positions (y coordinates)
        self._current_line_idx = -1
        self._current_line_v_proj: np.ndarray = np.array([])  # Store vertical projection for current line
        self._current_line_binary: Optional[np.ndarray] = None  # Store binary image for current line

        self._base_scale_factor = 1.0
        self._zoom_scale = 1.0
        self._min_zoom = 0.1
        self._max_zoom = 10.0
        self._image_offset = QPoint(0, 0)

        self._setup_ui()
        self._detect_lines()  # Step 1: detect lines first

    def _setup_ui(self):
        """Setup the UI components."""
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # Top info label
        self.info_label = QLabel(_("Step 1: Horizontal projection - click on a green line to select it"))
        self.info_label.setStyleSheet("""
            QLabel {
                background-color: #4a90d9;
                color: white;
                padding: 10px;
                font-weight: bold;
                font-size: 14px;
                border-radius: 4px;
            }
        """)
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)

        # Main splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)

        # Left panel - Main image display
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # Zoom controls
        zoom_widget = QWidget()
        zoom_layout = QHBoxLayout(zoom_widget)
        zoom_layout.setContentsMargins(0, 5, 0, 5)

        self.btn_zoom_out = QPushButton("-")
        self.btn_zoom_out.setFixedSize(30, 30)
        self.btn_zoom_out.setToolTip(_("Zoom Out"))
        self.btn_zoom_out.clicked.connect(lambda: self._zoom_by_factor(0.8))
        zoom_layout.addWidget(self.btn_zoom_out)

        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(10, 500)
        self.zoom_slider.setValue(100)
        self.zoom_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.zoom_slider.valueChanged.connect(self._on_zoom_slider_changed)
        zoom_layout.addWidget(self.zoom_slider, 1)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedSize(30, 30)
        self.btn_zoom_in.setToolTip(_("Zoom In"))
        self.btn_zoom_in.clicked.connect(lambda: self._zoom_by_factor(1.25))
        zoom_layout.addWidget(self.btn_zoom_in)

        self.btn_fit = QPushButton(_("Fit"))
        self.btn_fit.setFixedHeight(30)
        self.btn_fit.clicked.connect(self._fit_to_window)
        zoom_layout.addWidget(self.btn_fit)

        self.btn_reset = QPushButton(_("100%"))
        self.btn_reset.setFixedHeight(30)
        self.btn_reset.clicked.connect(self._reset_zoom)
        zoom_layout.addWidget(self.btn_reset)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setFixedWidth(60)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        zoom_layout.addWidget(self.zoom_label)

        # Clear all markers button
        zoom_layout.addSpacing(20)
        self.btn_clear_markers = QPushButton(_("Clear Markers"))
        self.btn_clear_markers.setFixedHeight(30)
        self.btn_clear_markers.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 5px 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        self.btn_clear_markers.setToolTip(_("Clear all projection markers"))
        self.btn_clear_markers.clicked.connect(self.clear_projection_markers)
        zoom_layout.addWidget(self.btn_clear_markers)

        left_layout.addWidget(zoom_widget)

        # Main scroll area for image
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.image_label = ProjectionImageLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.region_clicked.connect(self._on_region_clicked)
        self.image_label.zoom_requested.connect(self._on_zoom_requested)
        self.image_label.pan_requested.connect(self._on_pan_requested)
        self.scroll_area.setWidget(self.image_label)

        left_layout.addWidget(self.scroll_area)
        splitter.addWidget(left_widget)

        # Right panel - Projections and results
        right_widget = QWidget()
        right_widget.setMaximumWidth(450)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(10)

        # Detection parameters group
        params_group = QGroupBox(_("Detection Parameters"))
        params_layout = QGridLayout(params_group)

        # Min line height
        params_layout.addWidget(QLabel(_("Min Line Height:")), 0, 0)
        self.min_line_height = QSpinBox()
        self.min_line_height.setRange(5, 100)
        self.min_line_height.setValue(10)
        params_layout.addWidget(self.min_line_height, 0, 1)

        # Min char width
        params_layout.addWidget(QLabel(_("Min Char Width:")), 1, 0)
        self.min_char_width = QSpinBox()
        self.min_char_width.setRange(3, 50)
        self.min_char_width.setValue(5)
        params_layout.addWidget(self.min_char_width, 1, 1)

        # Line threshold
        params_layout.addWidget(QLabel(_("Line Threshold:")), 2, 0)
        self.line_threshold = QDoubleSpinBox()
        self.line_threshold.setRange(0.01, 0.5)
        self.line_threshold.setSingleStep(0.01)
        self.line_threshold.setValue(0.05)
        params_layout.addWidget(self.line_threshold, 2, 1)

        # Char threshold
        params_layout.addWidget(QLabel(_("Char Threshold:")), 3, 0)
        self.char_threshold = QDoubleSpinBox()
        self.char_threshold.setRange(0.01, 0.5)
        self.char_threshold.setSingleStep(0.01)
        self.char_threshold.setValue(0.05)
        params_layout.addWidget(self.char_threshold, 3, 1)

        # Char gap
        params_layout.addWidget(QLabel(_("Char Gap:")), 4, 0)
        self.char_gap = QSpinBox()
        self.char_gap.setRange(1, 20)
        self.char_gap.setValue(3)
        params_layout.addWidget(self.char_gap, 4, 1)

        right_layout.addWidget(params_group)

        # Redetect buttons
        btn_layout = QHBoxLayout()
        self.btn_detect_lines = QPushButton(_("Detect Lines"))
        self.btn_detect_lines.setStyleSheet("""
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px;
                font-weight: bold;
            }
        """)
        self.btn_detect_lines.clicked.connect(self._detect_lines)
        btn_layout.addWidget(self.btn_detect_lines)

        self.btn_detect_chars = QPushButton(_("Detect Characters"))
        self.btn_detect_chars.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.btn_detect_chars.setEnabled(False)
        self.btn_detect_chars.clicked.connect(self._detect_characters_in_current_line)
        btn_layout.addWidget(self.btn_detect_chars)

        right_layout.addLayout(btn_layout)

        # Projection visualization tabs
        proj_group = QGroupBox(_("Projection Visualization"))
        proj_layout = QVBoxLayout(proj_group)

        self.projection_tabs = QTabWidget()

        # Tab 1: Vertical Projection (Line detection)
        self.v_proj_widget = QWidget()
        v_proj_layout = QVBoxLayout(self.v_proj_widget)
        v_proj_layout.setContentsMargins(5, 5, 5, 5)

        # Vertical projection zoom controls
        v_zoom_layout = QHBoxLayout()
        self.v_zoom_label = QLabel("100%")
        self.v_zoom_label.setFixedWidth(50)
        v_zoom_layout.addWidget(self.v_zoom_label)

        self.v_zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.v_zoom_slider.setRange(50, 300)
        self.v_zoom_slider.setValue(100)
        self.v_zoom_slider.valueChanged.connect(self._on_v_zoom_changed)
        v_zoom_layout.addWidget(self.v_zoom_slider)
        v_proj_layout.addLayout(v_zoom_layout)

        self.v_proj_scroll = QScrollArea()
        self.v_proj_scroll.setWidgetResizable(True)
        self.v_proj_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.v_proj_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.v_proj_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.v_proj_image_label = ClickableVProjectionLabel(_("Vertical projection not available"))
        self.v_proj_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.v_proj_image_label.setMinimumHeight(120)
        self.v_proj_image_label.setStyleSheet("background-color: #2d2d2d; color: #888888;")
        self.v_proj_image_label.row_clicked.connect(self._on_v_projection_row_clicked)
        self.v_proj_scroll.setWidget(self.v_proj_image_label)
        v_proj_layout.addWidget(self.v_proj_scroll)

        # Click detail label for vertical projection
        self.v_proj_detail_label = QLabel(_("Click on the projection bar to see details"))
        self.v_proj_detail_label.setStyleSheet("""
            color: #4a90d9;
            font-weight: bold;
            padding: 5px;
            background-color: #f0f0f0;
            border-radius: 4px;
        """)
        v_proj_layout.addWidget(self.v_proj_detail_label)

        self.lines_info_label = QLabel(_("Lines detected: 0"))
        self.lines_info_label.setStyleSheet("color: #666666; padding: 5px;")
        v_proj_layout.addWidget(self.lines_info_label)

        # Selected line info label
        self.line_height_label = QLabel(_("Line height: -"))
        self.line_height_label.setStyleSheet("""
            color: #4a90d9;
            font-weight: bold;
            padding: 5px;
            background-color: #f0f0f0;
            border-radius: 4px;
        """)
        v_proj_layout.addWidget(self.line_height_label)

        # Table detection controls (moved to vertical projection tab)
        table_group = QGroupBox(_("Table Detection"))
        table_layout = QGridLayout(table_group)

        # Vertical projection peak (for detecting vertical lines/columns)
        table_layout.addWidget(QLabel(_("Vertical Peak (% of max):")), 0, 0)
        self.table_v_peak_spin = QDoubleSpinBox()
        self.table_v_peak_spin.setRange(1, 100)
        self.table_v_peak_spin.setValue(40)
        self.table_v_peak_spin.setSingleStep(5)
        self.table_v_peak_spin.setSuffix("%")
        table_layout.addWidget(self.table_v_peak_spin, 0, 1)

        # Horizontal projection peak (for detecting horizontal lines/rows)
        table_layout.addWidget(QLabel(_("Horizontal Peak (% of max):")), 1, 0)
        self.table_h_peak_spin = QDoubleSpinBox()
        self.table_h_peak_spin.setRange(1, 100)
        self.table_h_peak_spin.setValue(30)
        self.table_h_peak_spin.setSingleStep(5)
        self.table_h_peak_spin.setSuffix("%")
        table_layout.addWidget(self.table_h_peak_spin, 1, 1)

        self.btn_detect_table = QPushButton(_("Detect Table"))
        self.btn_detect_table.setStyleSheet("""
            QPushButton {
                background-color: #e67e22;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.btn_detect_table.setEnabled(False)
        self.btn_detect_table.clicked.connect(self._detect_table_by_peak)
        table_layout.addWidget(self.btn_detect_table, 2, 0, 1, 2)

        v_proj_layout.addWidget(table_group)

        self.projection_tabs.addTab(self.v_proj_widget, _("Vertical Projection"))

        # Tab 2: Horizontal Projection (Character detection)
        self.h_proj_widget = QWidget()
        h_proj_layout = QVBoxLayout(self.h_proj_widget)
        h_proj_layout.setContentsMargins(5, 5, 5, 5)

        # Horizontal projection zoom controls
        h_zoom_layout = QHBoxLayout()
        self.h_zoom_label = QLabel("100%")
        self.h_zoom_label.setFixedWidth(50)
        h_zoom_layout.addWidget(self.h_zoom_label)

        self.h_zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.h_zoom_slider.setRange(50, 300)
        self.h_zoom_slider.setValue(100)
        self.h_zoom_slider.valueChanged.connect(self._on_h_zoom_changed)
        h_zoom_layout.addWidget(self.h_zoom_slider)
        h_proj_layout.addLayout(h_zoom_layout)

        self.h_proj_scroll = QScrollArea()
        self.h_proj_scroll.setWidgetResizable(True)
        self.h_proj_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.h_proj_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.h_proj_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.h_proj_image_label = ClickableZoomableProjectionLabel(_("Select a line first"))
        self.h_proj_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.h_proj_image_label.setMinimumHeight(120)
        self.h_proj_image_label.setStyleSheet("background-color: #2d2d2d; color: #888888;")
        self.h_proj_image_label.column_clicked.connect(self._on_projection_column_clicked)
        self.h_proj_scroll.setWidget(self.h_proj_image_label)
        h_proj_layout.addWidget(self.h_proj_scroll)

        # Click detail label for horizontal projection
        self.h_proj_detail_label = QLabel(_("Click on the projection bar to see details"))
        self.h_proj_detail_label.setStyleSheet("""
            color: #4a90d9;
            font-weight: bold;
            padding: 5px;
            background-color: #f0f0f0;
            border-radius: 4px;
        """)
        h_proj_layout.addWidget(self.h_proj_detail_label)

        # Peak threshold extraction controls
        peak_group = QGroupBox(_("Peak Threshold Extraction"))
        peak_layout = QGridLayout(peak_group)

        peak_layout.addWidget(QLabel(_("Peak Threshold (% of max):")), 0, 0)
        self.peak_threshold_spin = QDoubleSpinBox()
        self.peak_threshold_spin.setRange(1, 100)
        self.peak_threshold_spin.setValue(30)
        self.peak_threshold_spin.setSingleStep(5)
        self.peak_threshold_spin.setSuffix("%")
        peak_layout.addWidget(self.peak_threshold_spin, 0, 1)

        self.btn_extract_by_peak = QPushButton(_("Extract Regions"))
        self.btn_extract_by_peak.setStyleSheet("""
            QPushButton {
                background-color: #9b59b6;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.btn_extract_by_peak.setEnabled(False)
        self.btn_extract_by_peak.clicked.connect(self._extract_regions_by_peak)
        peak_layout.addWidget(self.btn_extract_by_peak, 1, 0, 1, 2)

        h_proj_layout.addWidget(peak_group)

        self.chars_info_label = QLabel(_("Characters detected: 0"))
        self.chars_info_label.setStyleSheet("color: #666666; padding: 5px;")
        h_proj_layout.addWidget(self.chars_info_label)

        self.projection_tabs.addTab(self.h_proj_widget, _("Horizontal Projection"))

        proj_layout.addWidget(self.projection_tabs)
        right_layout.addWidget(proj_group)

        # Results group
        results_group = QGroupBox(_("Recognition Results"))
        results_layout = QVBoxLayout(results_group)

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText(_("Click on a line first, then click on characters to recognize them"))
        self.result_text.setMaximumHeight(150)
        results_layout.addWidget(self.result_text)

        self.btn_recognize_all = QPushButton(_("Recognize All Characters"))
        self.btn_recognize_all.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 10px;
                font-weight: bold;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.btn_recognize_all.setEnabled(False)
        self.btn_recognize_all.clicked.connect(self._recognize_all_characters)
        results_layout.addWidget(self.btn_recognize_all)

        right_layout.addWidget(results_group)

        # Back button (to go back to line selection)
        self.btn_back = QPushButton(_("Back to Line Selection"))
        self.btn_back.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 10px;
                font-weight: bold;
            }
        """)
        self.btn_back.clicked.connect(self._back_to_line_selection)
        self.btn_back.setVisible(False)
        right_layout.addWidget(self.btn_back)

        right_layout.addStretch()

        # Close button
        self.btn_close = QPushButton(_("Close"))
        self.btn_close.clicked.connect(self.accept)
        right_layout.addWidget(self.btn_close)

        splitter.addWidget(right_widget)

    def _zoom_by_factor(self, factor: float):
        """Zoom by a relative factor."""
        new_zoom = self._zoom_scale * factor
        self._set_zoom(new_zoom)

    def _set_zoom(self, zoom: float):
        """Set absolute zoom level."""
        self._zoom_scale = max(self._min_zoom, min(self._max_zoom, zoom))
        self._update_image_display()

        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(self._zoom_scale * 100))
        self.zoom_slider.blockSignals(False)
        self.zoom_label.setText(f"{int(self._zoom_scale * 100)}%")

    def _on_zoom_slider_changed(self, value: int):
        """Handle zoom slider change."""
        self._zoom_scale = value / 100.0
        self._update_image_display()
        self.zoom_label.setText(f"{value}%")

    def _on_zoom_requested(self, factor: float, mouse_pos: QPoint):
        """Handle zoom request from mouse wheel."""
        h_scroll = self.scroll_area.horizontalScrollBar().value()
        v_scroll = self.scroll_area.verticalScrollBar().value()

        old_scale = self._zoom_scale
        label_pos = self.image_label.mapFrom(self.scroll_area.viewport(), mouse_pos)
        img_x = (label_pos.x() - self._image_offset.x()) / old_scale
        img_y = (label_pos.y() - self._image_offset.y()) / old_scale

        new_zoom = self._zoom_scale * factor
        self._set_zoom(new_zoom)

        new_label_x = int(img_x * self._zoom_scale + self._image_offset.x())
        new_label_y = int(img_y * self._zoom_scale + self._image_offset.y())

        h_delta = new_label_x - label_pos.x()
        v_delta = new_label_y - label_pos.y()

        self.scroll_area.horizontalScrollBar().setValue(h_scroll + h_delta)
        self.scroll_area.verticalScrollBar().setValue(v_scroll + v_delta)

    def _on_pan_requested(self, delta: QPoint):
        """Handle pan request from mouse drag."""
        h_scroll = self.scroll_area.horizontalScrollBar().value()
        v_scroll = self.scroll_area.verticalScrollBar().value()

        self.scroll_area.horizontalScrollBar().setValue(h_scroll + delta.x())
        self.scroll_area.verticalScrollBar().setValue(v_scroll + delta.y())

    def _fit_to_window(self):
        """Fit image to window size."""
        if self._display_image is None:
            return

        viewport_size = self.scroll_area.viewport().size()
        img_h, img_w = self._display_image.shape[:2]

        scale_w = viewport_size.width() / img_w
        scale_h = viewport_size.height() / img_h

        self._base_scale_factor = min(scale_w, scale_h) * 0.95
        self._zoom_scale = 1.0
        self._set_zoom(1.0)

    def _reset_zoom(self):
        """Reset zoom to 100%."""
        self._zoom_scale = 1.0
        self._set_zoom(1.0)

    def _detect_lines(self):
        """Step 1: Detect lines using horizontal projection."""
        try:
            # Convert to grayscale and binarize
            gray = cv2.cvtColor(self._original_image, cv2.COLOR_BGR2GRAY)
            thresh_result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            binary = thresh_result[1]
            self._binary_image = binary

            # Calculate horizontal projection (row sums)
            h_proj = np.sum(binary, axis=1)

            # Find lines using threshold
            self._line_boxes = self._find_lines(h_proj)

            # Create display image with line boxes
            self._display_image = self._original_image.copy()
            for x, y, w, h in self._line_boxes:
                cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Update main display
            self.image_label.set_regions(self._line_boxes)
            self._update_image_display()

            # Update vertical projection visualization (showing horizontal projection data)
            self._show_vertical_projection_for_lines(h_proj)

            # Update info
            self.lines_info_label.setText(_("Lines detected: {count}").format(count=len(self._line_boxes)))
            self.info_label.setText(_("Step 1: Click on a green line to select it"))

            # Reset line height label
            self.line_height_label.setText(_("Line height: -"))

            # Clear horizontal projection
            self.h_proj_image_label.setText(_("Select a line first"))
            self.h_proj_image_label.setPixmap(QPixmap())
            self.h_proj_image_label.set_projection_data(np.array([]), 0)
            self.h_proj_detail_label.setText(_("Click on the projection bar to see details"))
            self.chars_info_label.setText(_("Characters detected: 0"))
            self._current_line_v_proj = np.array([])
            self._current_line_binary = None
            self.btn_extract_by_peak.setEnabled(False)

            # Enable table detection button after lines are detected
            self.btn_detect_table.setEnabled(True)

            # Clear vertical projection detail and markers
            self.v_proj_detail_label.setText(_("Click on the projection bar to see details"))
            self.clear_projection_markers()

            # Clear table boxes and lines
            self._table_boxes = []
            self._table_lines = []

            # Reset character detection
            self._character_boxes = []
            self._current_line_idx = -1
            self.btn_detect_chars.setEnabled(False)
            self.btn_recognize_all.setEnabled(False)
            self.btn_back.setVisible(False)

            # Switch to vertical projection tab
            self.projection_tabs.setCurrentIndex(0)

        except Exception as e:
            print(f"Error in _detect_lines: {e}")
            QMessageBox.critical(self, _("Error"), f"{ _('Detection failed') }: {str(e)}")

    def _find_lines(self, h_proj: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Find text lines from horizontal projection.
        Returns list of (x, y, w, h) boxes."""
        lines = []

        # Smooth projection
        window_size = 3
        if len(h_proj) >= window_size:
            kernel = np.ones(window_size) / window_size
            smoothed = np.convolve(h_proj, kernel, mode='same')
        else:
            smoothed = h_proj

        max_proj = np.max(smoothed)
        if max_proj == 0:
            return lines

        threshold = max_proj * self.line_threshold.value()
        min_line_h = self.min_line_height.value()

        in_line = False
        line_start = 0

        img_width = self._original_image.shape[1]

        for i, val in enumerate(smoothed):
            if val > threshold and not in_line:
                in_line = True
                line_start = i
            elif val <= threshold and in_line:
                in_line = False
                if i - line_start >= min_line_h:
                    # Store as (x, y, w, h) where x=0, w=full width
                    lines.append((0, line_start, img_width, i - line_start))

        if in_line and len(smoothed) - line_start >= min_line_h:
            lines.append((0, line_start, img_width, len(smoothed) - line_start))

        return lines

    def _on_region_clicked(self, region_idx: int):
        """Handle click on a region."""
        if self._current_line_idx == -1:
            # Step 1: Line selection (first time)
            if 0 <= region_idx < len(self._line_boxes):
                self._select_line(region_idx)
        elif not self._character_boxes:
            # Line selected but characters not yet detected - allow reselecting lines
            if 0 <= region_idx < len(self._line_boxes):
                self._select_line(region_idx)
        else:
            # Step 3: Character selection
            if 0 <= region_idx < len(self._character_boxes):
                self._on_character_clicked(region_idx)

    def _select_line(self, line_idx: int):
        """Select a line and show vertical projection."""
        self._current_line_idx = line_idx

        # Highlight selected line in main image
        self._display_image = self._original_image.copy()

        for i, (x, y, w, h) in enumerate(self._line_boxes):
            if i == line_idx:
                # Selected line in red (thicker border)
                cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 0, 255), 3)
            else:
                # Other lines in green
                cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        self._update_image_display()

        # Enable character detection button
        self.btn_detect_chars.setEnabled(True)

        # Update info
        x, y, w, h = self._line_boxes[line_idx]
        self.info_label.setText(
            _("Step 2: Line {idx} selected (y={start}-{end}). Click 'Detect Characters' to continue").format(
                idx=line_idx + 1, start=y, end=y+h)
        )

        # Update line height label
        self.line_height_label.setText(
            _("Line {idx}: height={height}px, y={start}-{end}").format(
                idx=line_idx + 1, height=h, start=y, end=y+h)
        )

        # Show horizontal projection for selected line
        self._show_horizontal_projection_for_line(line_idx)

        # Clear previous projection markers from main image
        self.clear_projection_markers()

        # Switch to horizontal projection tab
        self.projection_tabs.setCurrentIndex(1)

    def _show_horizontal_projection_for_line(self, line_idx: int):
        """Show horizontal projection for selected line."""
        x, y, w, h = self._line_boxes[line_idx]
        line_binary = self._binary_image[y:y+h, :]

        # Calculate vertical projection (column sums for this line) - show as horizontal projection
        v_proj = np.sum(line_binary, axis=0)

        # Store projection data for peak extraction
        self._current_line_v_proj = v_proj
        self._current_line_binary = line_binary

        # Enable extract button and table detection button
        self.btn_extract_by_peak.setEnabled(True)
        self.btn_detect_table.setEnabled(True)

        # Show visualization in horizontal projection tab
        self._show_horizontal_projection(v_proj)

    def _show_horizontal_projection(self, v_proj: np.ndarray):
        """Show horizontal projection visualization (shows vertical projection data as horizontal bars).
        Width matches the image width for accurate alignment."""
        if self._original_image is None:
            return

        img_width = self._original_image.shape[1]
        vis_height = 150  # Fixed height for the projection visualization

        # Create visualization: width matches image width, height is fixed
        h_vis = np.zeros((vis_height, img_width), dtype=np.uint8)
        max_h = np.max(v_proj) if len(v_proj) > 0 else 0

        if max_h > 0:
            proj_normalized = v_proj / max_h * (vis_height - 10)
            # Draw horizontal bars from bottom to top
            for i, val in enumerate(proj_normalized):
                if 0 <= i < len(v_proj) and i < img_width:
                    line_len = min(int(val), vis_height - 1)
                    cv2.line(h_vis, (i, vis_height - 1), (i, vis_height - 1 - line_len), 255, 1)

        # Add grid (every 10% of image width)
        for i in range(0, img_width, max(1, img_width // 10)):
            cv2.line(h_vis, (i, 0), (i, vis_height - 1), 64, 1)

        h_vis_rgb = cv2.cvtColor(h_vis, cv2.COLOR_GRAY2RGB)
        h_vis_rgb = np.ascontiguousarray(h_vis_rgb)

        height, width = h_vis_rgb.shape[:2]
        q_image = QImage(h_vis_rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        # Scale to fit label while maintaining aspect ratio
        scaled_pixmap = pixmap.scaled(
            self.h_proj_image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.h_proj_image_label.set_projection_pixmap(pixmap)
        self.h_proj_image_label.set_projection_data(v_proj, img_width)

        # Reset zoom when showing new projection
        self.h_zoom_slider.setValue(100)

    def _on_projection_column_clicked(self, column: int, value: float, img_x: int):
        """Handle click on horizontal projection bar - draw vertical line on main image."""
        # Calculate normalized value (percentage of max)
        max_val = np.max(self.h_proj_image_label._projection_data) if len(self.h_proj_image_label._projection_data) > 0 else 1
        percentage = (value / max_val * 100) if max_val > 0 else 0

        self.h_proj_detail_label.setText(
            _("Column: {col}, Value: {val:.0f}, Peak: {pct:.1f}%").format(
                col=column, val=value, pct=percentage
            )
        )

        # Draw vertical blue line on main image at clicked column
        self._draw_projection_marker_on_image(v_line_x=img_x)

    def _extract_regions_by_peak(self):
        """Extract regions where projection value exceeds the Peak threshold."""
        if len(self._current_line_v_proj) == 0 or self._current_line_idx < 0:
            QMessageBox.warning(self, _("Warning"), _("Please select a line first"))
            return

        # Get threshold percentage
        threshold_pct = self.peak_threshold_spin.value() / 100.0
        max_val = np.max(self._current_line_v_proj)
        threshold = max_val * threshold_pct

        # Find continuous regions above threshold
        regions = []
        in_region = False
        start_idx = 0

        for i, val in enumerate(self._current_line_v_proj):
            if val > threshold and not in_region:
                in_region = True
                start_idx = i
            elif val <= threshold and in_region:
                in_region = False
                regions.append((start_idx, i))

        # Handle region that extends to end
        if in_region:
            regions.append((start_idx, len(self._current_line_v_proj)))

        if not regions:
            QMessageBox.information(self, _("Info"), _("No regions found above the Peak threshold"))
            return

        # Get line coordinates
        line_x, line_y, line_w, line_h = self._line_boxes[self._current_line_idx]

        # Create display image with extracted regions highlighted
        self._display_image = self._original_image.copy()

        # Draw all line boxes
        for i, (x, y, w, h) in enumerate(self._line_boxes):
            if i == self._current_line_idx:
                cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
            else:
                cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 255, 0), 1)

        # Draw extracted regions (different colors for each region)
        colors = [(255, 0, 0), (0, 255, 255), (255, 255, 0), (255, 0, 255), (128, 255, 128)]
        extracted_boxes = []

        for idx, (start, end) in enumerate(regions):
            color = colors[idx % len(colors)]
            x1 = start
            x2 = end
            y1 = line_y
            y2 = line_y + line_h

            # Draw region box
            cv2.rectangle(self._display_image, (x1, y1), (x2, y2), color, 2)

            # Add region number
            cv2.putText(self._display_image, f"{idx+1}", (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            extracted_boxes.append((x1, y1, x2 - x1, y2 - y1))

        # Update display
        self.image_label.set_regions(extracted_boxes)
        self._update_image_display()

        # Store as character boxes for recognition
        self._character_boxes = extracted_boxes

        # Update info
        self.chars_info_label.setText(
            _("Regions extracted: {count} (Peak > {pct}%)").format(
                count=len(regions), pct=int(threshold_pct * 100)
            )
        )
        self.info_label.setText(
            _("Step 3: Click on a colored region box to recognize it")
        )

        # Enable recognition buttons
        self.btn_recognize_all.setEnabled(True)
        self.btn_back.setVisible(True)

        # Show extracted regions in result text
        self.result_text.append("\n" + _("=== Peak Threshold Extraction ==="))
        self.result_text.append(_("Threshold: {pct}% of max ({val:.0f})").format(
            pct=int(threshold_pct * 100), val=threshold))
        self.result_text.append(_("Regions found: {count}").format(count=len(regions)))
        for idx, (start, end) in enumerate(regions):
            width = end - start
            self.result_text.append(f"  [{idx+1}] x={start}-{end}, width={width}px")

    def _detect_table_by_peak(self):
        """Detect table using both vertical and horizontal projections.
        Uses the shared detect_table_lines function from core.operations."""
        if self._original_image is None:
            QMessageBox.warning(self, _("Warning"), _("Please load an image first"))
            return

        # Get thresholds from UI
        v_peak_pct = self.table_v_peak_spin.value()
        h_peak_pct = self.table_h_peak_spin.value()

        # Use the shared table detection function
        from core.operations import detect_table_lines
        v_lines, h_lines, v_outer_flags, h_outer_flags, result_image, description = detect_table_lines(
            self._original_image,
            v_peak_threshold=v_peak_pct,
            h_peak_threshold=h_peak_pct
        )

        if not v_lines and not h_lines:
            QMessageBox.information(self, _("Info"), _("No table lines found. Try adjusting the thresholds."))
            return

        # Draw existing line boxes and character boxes on the result image
        if self._current_line_idx >= 0:
            for i, (x, y, w, h) in enumerate(self._line_boxes):
                color = (0, 0, 255) if i == self._current_line_idx else (0, 255, 0)
                cv2.rectangle(result_image, (x, y), (x + w, y + h), color, 2 if i == self._current_line_idx else 1)

        for (x, y, w, h) in self._character_boxes:
            cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        self._display_image = result_image

        # Build table_lines list for internal tracking using outer flags from detection
        table_lines = []
        for idx, (start_x, end_x) in enumerate(v_lines):
            line_x = (start_x + end_x) // 2
            is_outer = v_outer_flags[idx]
            table_lines.append(('v', line_x, start_x, end_x, is_outer))

        for idx, (start_y, end_y) in enumerate(h_lines):
            line_y = (start_y + end_y) // 2
            is_outer = h_outer_flags[idx]
            table_lines.append(('h', line_y, start_y, end_y, is_outer))

        self._update_image_display()
        self._table_lines = table_lines

        # Update info
        self.lines_info_label.setText(
            _("Table grid: {v} vertical, {h} horizontal lines").format(
                v=len(v_lines), h=len(h_lines)))
        self.info_label.setText(_("Red=outer borders, Orange=inner borders"))
        self.btn_back.setVisible(True)

        # Show results
        self.result_text.append("\n" + _("=== Table Grid Detection ==="))
        self.result_text.append(_("Vertical Peak: {v_pct}%, Horizontal Peak: {h_pct}%").format(
            v_pct=int(v_peak_pct), h_pct=int(h_peak_pct)))
        self.result_text.append(_("Vertical lines: {count}").format(count=len(v_lines)))
        for idx, (start, end) in enumerate(v_lines):
            line_type = _("Outer") if v_outer_flags[idx] else _("Inner")
            self.result_text.append(f"  [V{idx+1}] x={(start+end)//2} - {line_type}")
        self.result_text.append(_("Horizontal lines: {count}").format(count=len(h_lines)))
        for idx, (start, end) in enumerate(h_lines):
            line_type = _("Outer") if h_outer_flags[idx] else _("Inner")
            self.result_text.append(f"  [H{idx+1}] y={(start+end)//2} - {line_type}")

    def _show_vertical_projection_for_lines(self, h_proj: np.ndarray):
        """Show vertical projection visualization for lines (shows horizontal projection data as vertical bars).
        Height matches the image height for accurate alignment."""
        if self._original_image is None:
            return

        img_height = self._original_image.shape[0]
        vis_width = 150  # Fixed width for the projection visualization

        # Create visualization: height matches image height, width is fixed
        v_vis = np.zeros((img_height, vis_width), dtype=np.uint8)
        max_v = np.max(h_proj) if len(h_proj) > 0 else 0

        if max_v > 0:
            proj_normalized = h_proj / max_v * (vis_width - 10)
            # Draw vertical bars from right to left
            for i, val in enumerate(proj_normalized):
                if 0 <= i < len(h_proj):
                    line_len = min(int(val), vis_width - 1)
                    cv2.line(v_vis, (vis_width - 1, i), (vis_width - 1 - line_len, i), 255, 1)

        # Add grid (every 10% of image height)
        for i in range(0, img_height, max(1, img_height // 10)):
            cv2.line(v_vis, (0, i), (vis_width - 1, i), 64, 1)

        # Mark detected lines with horizontal lines
        for x, y, w, h in self._line_boxes:
            row_center_y = y + h // 2
            if 0 <= row_center_y < img_height:
                cv2.line(v_vis, (0, row_center_y), (vis_width - 1, row_center_y), (0, 255, 0), 2)

        v_vis_rgb = cv2.cvtColor(v_vis, cv2.COLOR_GRAY2RGB)
        v_vis_rgb = np.ascontiguousarray(v_vis_rgb)

        height, width = v_vis_rgb.shape[:2]
        q_image = QImage(v_vis_rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        # Scale to fit label while maintaining aspect ratio
        scaled_pixmap = pixmap.scaled(
            self.v_proj_image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.v_proj_image_label.set_projection_pixmap(pixmap)
        self.v_proj_image_label.set_projection_data(h_proj, img_height)

        # Reset zoom when showing new projection
        self.v_zoom_slider.setValue(100)

    def _on_v_projection_row_clicked(self, row: int, value: float, img_y: int):
        """Handle click on vertical projection bar - draw horizontal line on main image."""
        # Calculate normalized value (percentage of max)
        max_val = np.max(self.v_proj_image_label._projection_data) if len(self.v_proj_image_label._projection_data) > 0 else 1
        percentage = (value / max_val * 100) if max_val > 0 else 0

        self.v_proj_detail_label.setText(
            _("Row: {row}, Value: {val:.0f}, Peak: {pct:.1f}%").format(
                row=row, val=value, pct=percentage
            )
        )

        # Draw horizontal blue line on main image at clicked row
        self._draw_projection_marker_on_image(h_line_y=img_y)

    def _draw_projection_marker_on_image(self, v_line_x: int = -1, h_line_y: int = -1):
        """Draw blue marker lines on the main image.
        v_line_x: vertical line x coordinate (from horizontal projection click)
        h_line_y: horizontal line y coordinate (from vertical projection click)
        """
        if self._original_image is None:
            return

        # Start from current display image or original
        if self._display_image is not None:
            display_copy = self._display_image.copy()
        else:
            display_copy = self._original_image.copy()

        img_height, img_width = display_copy.shape[:2]

        # Draw vertical blue line (from horizontal projection click)
        if v_line_x >= 0 and v_line_x < img_width:
            cv2.line(display_copy, (v_line_x, 0), (v_line_x, img_height - 1), (255, 0, 0), 2)

        # Draw horizontal blue line (from vertical projection click)
        if h_line_y >= 0 and h_line_y < img_height:
            cv2.line(display_copy, (0, h_line_y), (img_width - 1, h_line_y), (255, 0, 0), 2)

        # Update display
        self._display_image = display_copy
        self._update_image_display()

    def clear_projection_markers(self):
        """Clear projection marker lines from main image."""
        if self._current_line_idx < 0:
            # No line selected, show all lines
            self._display_image = self._original_image.copy()
            for x, y, w, h in self._line_boxes:
                cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        else:
            # Line selected, show current selection
            self._display_image = self._original_image.copy()
            for i, (x, y, w, h) in enumerate(self._line_boxes):
                if i == self._current_line_idx:
                    cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
                else:
                    cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 255, 0), 1)

            # If character boxes exist, draw them
            for (x, y, w, h) in self._character_boxes:
                cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        self._update_image_display()

    def _on_v_zoom_changed(self, value: int):
        """Handle vertical projection zoom slider change."""
        zoom_factor = value / 100.0
        self.v_zoom_label.setText(f"{value}%")
        self.v_proj_image_label.set_zoom(zoom_factor)

    def _on_h_zoom_changed(self, value: int):
        """Handle horizontal projection zoom slider change."""
        zoom_factor = value / 100.0
        self.h_zoom_label.setText(f"{value}%")
        self.h_proj_image_label.set_zoom(zoom_factor)

    def _detect_characters_in_current_line(self):
        """Step 2: Detect characters in selected line."""
        if self._current_line_idx < 0:
            return

        try:
            lx, ly, lw, lh = self._line_boxes[self._current_line_idx]
            line_binary = self._binary_image[ly:ly+lh, :]

            # Calculate vertical projection for this line
            v_proj = np.sum(line_binary, axis=0)

            # Find character regions
            self._character_boxes = self._find_characters(v_proj, ly, ly+lh)

            # Update display with character boxes
            self._display_image = self._original_image.copy()

            # Draw all line boxes
            for i, (x, y, w, h) in enumerate(self._line_boxes):
                if i == self._current_line_idx:
                    cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
                else:
                    cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 255, 0), 1)

            # Draw character boxes on selected line
            for (x, y, w, h) in self._character_boxes:
                cv2.rectangle(self._display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Update
            self.image_label.set_regions(self._character_boxes)
            self._update_image_display()

            # Update info
            self.chars_info_label.setText(
                _("Characters detected: {count}").format(count=len(self._character_boxes))
            )
            self.info_label.setText(
                _("Step 3: Click on a green character box to recognize it")
            )

            # Enable buttons
            self.btn_recognize_all.setEnabled(True)
            self.btn_back.setVisible(True)

            # Show horizontal projection (actually shows vertical projection data for characters)
            self._show_horizontal_projection(v_proj)

            # Switch to horizontal projection tab
            self.projection_tabs.setCurrentIndex(1)

        except Exception as e:
            QMessageBox.critical(self, _("Error"), f"{ _('Character detection failed') }: {str(e)}")

    def _find_characters(self, v_proj: np.ndarray, line_y_start: int, line_y_end: int) -> List[Tuple[int, int, int, int]]:
        """Find characters from vertical projection."""
        chars = []

        # Smooth projection
        window_size = 3
        if len(v_proj) >= window_size:
            kernel = np.ones(window_size) / window_size
            smoothed = np.convolve(v_proj, kernel, mode='same')
        else:
            smoothed = v_proj

        max_proj = np.max(smoothed)
        if max_proj == 0:
            return chars

        threshold = max_proj * self.char_threshold.value()
        min_char_w = self.min_char_width.value()
        char_gap = self.char_gap.value()

        in_char = False
        char_start = 0

        for i, val in enumerate(smoothed):
            if val > threshold and not in_char:
                in_char = True
                char_start = i
            elif val <= threshold and in_char:
                in_char = False
                if i - char_start >= min_char_w:
                    chars.append((char_start, line_y_start, i - char_start, line_y_end - line_y_start))

        if in_char and len(smoothed) - char_start >= min_char_w:
            chars.append((char_start, line_y_start, len(smoothed) - char_start, line_y_end - line_y_start))

        # Merge nearby characters
        if len(chars) > 1:
            merged = [chars[0]]
            for current in chars[1:]:
                last = merged[-1]
                if current[0] - (last[0] + last[2]) <= char_gap:
                    merged[-1] = (last[0], last[1], current[0] + current[2] - last[0], last[3])
                else:
                    merged.append(current)
            chars = merged

        return chars

    def _on_character_clicked(self, char_idx: int):
        """Handle click on a character box."""
        if char_idx < 0 or char_idx >= len(self._character_boxes):
            return

        x, y, w, h = self._character_boxes[char_idx]
        char_image = self._original_image[y:y + h, x:x + w]

        try:
            result = ImageProcessor.recognize_text(char_image, "easyocr", "ch_sim+en")
            text = result[0]
            self.result_text.append(f"[{char_idx + 1}] ({x}, {y}, {w}x{h}): {text.strip()}")

            # Highlight
            self._highlight_character(char_idx)

        except Exception as e:
            QMessageBox.warning(self, _("Recognition Error"), str(e))

    def _highlight_character(self, char_idx: int):
        """Highlight the selected character box."""
        if self._current_line_idx < 0:
            return

        display_copy = self._original_image.copy()

        # Draw line boxes
        for i, (x, y, w, h) in enumerate(self._line_boxes):
            if i == self._current_line_idx:
                cv2.rectangle(display_copy, (x, y), (x + w, y + h), (0, 0, 255), 2)
            else:
                cv2.rectangle(display_copy, (x, y), (x + w, y + h), (0, 255, 0), 1)

        # Draw character boxes
        for idx, (x, y, w, h) in enumerate(self._character_boxes):
            if idx == char_idx:
                cv2.rectangle(display_copy, (x, y), (x + w, y + h), (0, 0, 255), 3)
            else:
                cv2.rectangle(display_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)

        self._display_image = display_copy
        self._update_image_display()

    def _recognize_all_characters(self):
        """Recognize all detected characters."""
        if not self._character_boxes:
            QMessageBox.information(self, _("Info"), _("No characters detected"))
            return

        self.btn_recognize_all.setEnabled(False)
        self.result_text.append(_("Recognizing all characters..."))

        all_texts = []

        for idx, (x, y, w, h) in enumerate(self._character_boxes):
            try:
                char_image = self._original_image[y:y + h, x:x + w]
                result = ImageProcessor.recognize_text(char_image, "easyocr", "ch_sim+en")
                text = result[0]
                if text.strip():
                    all_texts.append(text.strip())
                    self.result_text.append(f"[{idx + 1}]: {text.strip()}")
            except Exception as e:
                self.result_text.append(f"[{idx + 1}]: (error: {str(e)})")

        self.result_text.append("\n" + _("Combined text: ") + "".join(all_texts))
        self.btn_recognize_all.setEnabled(True)

    def _back_to_line_selection(self):
        """Go back to line selection mode."""
        self._current_line_idx = -1
        self._character_boxes = []
        self._table_boxes = []
        self._table_lines = []
        self._current_line_v_proj = np.array([])
        self._current_line_binary = None
        self.btn_extract_by_peak.setEnabled(False)
        self.btn_detect_table.setEnabled(False)
        self.h_proj_detail_label.setText(_("Click on the projection bar to see details"))
        self.clear_projection_markers()
        self._detect_lines()

    def _update_image_display(self):
        """Update the image display."""
        if self._display_image is None:
            return

        image = self._display_image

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

        final_scale = self._base_scale_factor * self._zoom_scale

        scaled_size = QSize(
            int(pixmap.width() * final_scale),
            int(pixmap.height() * final_scale)
        )

        scaled_pixmap = pixmap.scaled(
            scaled_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.image_label.setPixmap(scaled_pixmap)
        self.image_label.setFixedSize(scaled_pixmap.size())

        viewport_size = self.scroll_area.viewport().size()
        label_width = scaled_pixmap.width()
        label_height = scaled_pixmap.height()
        offset_x = (viewport_size.width() - label_width) // 2
        offset_y = (viewport_size.height() - label_height) // 2
        self._image_offset = QPoint(max(0, offset_x), max(0, offset_y))
        self.image_label.set_scale_and_offset(final_scale, self._image_offset)

        # Center the image in scroll area
        h_scroll = self.scroll_area.horizontalScrollBar()
        v_scroll = self.scroll_area.verticalScrollBar()
        if label_width > viewport_size.width():
            h_scroll.setValue((label_width - viewport_size.width()) // 2)
        if label_height > viewport_size.height():
            v_scroll.setValue((label_height - viewport_size.height()) // 2)

    def resizeEvent(self, event):
        """Handle resize."""
        super().resizeEvent(event)
        if self._display_image is not None:
            viewport_size = self.scroll_area.viewport().size()
            img_h, img_w = self._display_image.shape[:2]
            scale_w = viewport_size.width() / img_w
            scale_h = viewport_size.height() / img_h
            self._base_scale_factor = min(scale_w, scale_h, 1.0) * 0.95
            self._update_image_display()
