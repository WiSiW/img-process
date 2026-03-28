"""
Custom image viewer widget for displaying OpenCV images in PyQt6.
"""
import numpy as np
import cv2
from PyQt6.QtWidgets import (QWidget, QLabel, QVBoxLayout, QHBoxLayout,
                             QScrollArea, QSizePolicy, QFrame)
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QPen
from PyQt6.QtCore import Qt, QSize, pyqtSignal, QRect

from translations.i18n import _, t


class ImageViewWidget(QWidget):
    """Widget for displaying OpenCV images with zoom and pan capabilities."""

    # Signal emitted when image is clicked
    image_clicked = pyqtSignal(int, int)  # x, y coordinates

    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_image: np.ndarray = None
        self._original_pixmap: QPixmap = None
        self._scaled_pixmap: QPixmap = None
        self._scale_factor = 1.0
        self._min_scale = 0.1
        self._max_scale = 10.0

        self._setup_ui()

    def _setup_ui(self):
        """Setup the UI components."""
        self.setStyleSheet("background-color: #2d2d2d;")

        # Main layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Scroll area for image
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: #2d2d2d;
                border: none;
            }
            QScrollBar:horizontal {
                background: #3d3d3d;
                height: 12px;
            }
            QScrollBar:vertical {
                background: #3d3d3d;
                width: 12px;
            }
            QScrollBar::handle {
                background: #606060;
                border-radius: 6px;
            }
            QScrollBar::handle:hover {
                background: #808080;
            }
        """)

        # Image label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.image_label.setStyleSheet("background-color: #2d2d2d;")
        self.image_label.setText(_("No image loaded"))
        self.image_label.setStyleSheet("""
            QLabel {
                background-color: #2d2d2d;
                color: #888888;
                font-size: 16px;
            }
        """)

        self.scroll_area.setWidget(self.image_label)
        layout.addWidget(self.scroll_area)

    def set_image(self, image: np.ndarray):
        """Set the current image to display."""
        if image is None:
            return

        self._current_image = image.copy()
        self._convert_to_pixmap()
        self._update_display()
        self.image_label.setText("")

    def get_image(self) -> np.ndarray:
        """Get the current image."""
        return self._current_image.copy() if self._current_image is not None else None

    def _convert_to_pixmap(self):
        """Convert OpenCV image to QPixmap."""
        if self._current_image is None:
            return

        image = self._current_image

        # Convert to QImage format
        if len(image.shape) == 2:  # Grayscale
            height, width = image.shape
            bytes_per_line = width
            q_image = QImage(image.data, width, height, bytes_per_line,
                            QImage.Format.Format_Grayscale8)
        else:  # Color (BGR)
            height, width, channels = image.shape
            if channels == 3:
                # Convert BGR to RGB
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                bytes_per_line = channels * width
                q_image = QImage(rgb_image.data, width, height, bytes_per_line,
                                QImage.Format.Format_RGB888)
            elif channels == 4:
                bytes_per_line = channels * width
                q_image = QImage(image.data, width, height, bytes_per_line,
                                QImage.Format.Format_ARGB32)

        self._original_pixmap = QPixmap.fromImage(q_image)
        self._scale_factor = 1.0

    def _update_display(self):
        """Update the displayed image with current scale."""
        if self._original_pixmap is None or self._original_pixmap.isNull():
            return

        scaled_size = QSize(
            int(self._original_pixmap.width() * self._scale_factor),
            int(self._original_pixmap.height() * self._scale_factor)
        )

        self._scaled_pixmap = self._original_pixmap.scaled(
            scaled_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.image_label.setPixmap(self._scaled_pixmap)
        self.image_label.resize(scaled_size)

    def zoom_in(self, factor: float = 1.25):
        """Zoom in by the given factor."""
        new_scale = self._scale_factor * factor
        if new_scale <= self._max_scale:
            self._scale_factor = new_scale
            self._update_display()

    def zoom_out(self, factor: float = 1.25):
        """Zoom out by the given factor."""
        new_scale = self._scale_factor / factor
        if new_scale >= self._min_scale:
            self._scale_factor = new_scale
            self._update_display()

    def reset_zoom(self):
        """Reset zoom to original size."""
        self._scale_factor = 1.0
        self._update_display()

    def fit_to_window(self):
        """Fit image to window size."""
        if self._original_pixmap is None or self._original_pixmap.isNull():
            return

        scroll_size = self.scroll_area.viewport().size()
        img_width = self._original_pixmap.width()
        img_height = self._original_pixmap.height()

        scale_w = scroll_size.width() / img_width
        scale_h = scroll_size.height() / img_height

        self._scale_factor = min(scale_w, scale_h) * 0.95  # 95% to leave some margin
        self._update_display()

    def get_scale_factor(self) -> float:
        """Get current scale factor."""
        return self._scale_factor

    def clear(self):
        """Clear the current image."""
        self._current_image = None
        self._original_pixmap = None
        self._scaled_pixmap = None
        self._scale_factor = 1.0
        self.image_label.clear()
        self.image_label.setText(_("No image loaded"))

    def has_image(self) -> bool:
        """Check if an image is loaded."""
        return self._current_image is not None

    def get_image_size(self) -> tuple:
        """Get the size of the current image."""
        if self._current_image is None:
            return (0, 0)
        return (self._current_image.shape[1], self._current_image.shape[0])


class ImageInfoWidget(QFrame):
    """Widget displaying image information."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        """Setup the UI."""
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Sunken)
        self.setStyleSheet("""
            QFrame {
                background-color: #f0f0f0;
                border: 1px solid #cccccc;
                border-radius: 4px;
                padding: 8px;
            }
            QLabel {
                color: #333333;
                font-size: 12px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(4)

        self.info_labels = {
            "dimensions": QLabel(f"{_('Dimensions')}: -"),
            "channels": QLabel(f"{_('Channels')}: -"),
            "dtype": QLabel(f"{_('Data Type')}: -"),
            "size": QLabel(f"{_('Memory')}: -")
        }

        for label in self.info_labels.values():
            layout.addWidget(label)

        layout.addStretch()

    def update_info(self, info: dict):
        """Update displayed information."""
        self.info_labels["dimensions"].setText(
            f"{_('Dimensions')}: {info.get('width', 0)} x {info.get('height', 0)}"
        )
        self.info_labels["channels"].setText(
            f"{_('Channels')}: {info.get('channels', 0)}"
        )
        self.info_labels["dtype"].setText(
            f"{_('Data Type')}: {info.get('dtype', 'unknown')}"
        )

        # Format memory size
        memory = info.get('memory_size', 0)
        if memory < 1024:
            size_str = f"{memory} B"
        elif memory < 1024 * 1024:
            size_str = f"{memory / 1024:.2f} KB"
        else:
            size_str = f"{memory / (1024 * 1024):.2f} MB"
        self.info_labels["size"].setText(f"{_('Memory')}: {size_str}")

    def clear(self):
        """Clear all information."""
        for label in self.info_labels.values():
            label.setText(label.text().split(":")[0] + ": -")
