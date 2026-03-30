"""
Custom image viewer widget for displaying OpenCV images in PyQt6.
Supports zoom, pan, screenshot/crop, drawing, and eraser tools.
"""
import numpy as np
import cv2
from PyQt6.QtWidgets import (QWidget, QLabel, QVBoxLayout, QHBoxLayout,
                            QScrollArea, QSizePolicy, QFrame, QColorDialog)
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QCursor
from PyQt6.QtCore import Qt, QSize, pyqtSignal, QRect, QPoint

from translations.i18n import _, t


class ImageViewWidget(QWidget):
    """Widget for displaying OpenCV images with zoom, pan, draw, and crop capabilities."""

    # Signals
    image_clicked = pyqtSignal(int, int)  # x, y coordinates
    crop_completed = pyqtSignal(QRect)  # crop region
    crop_rect_ready = pyqtSignal()  # crop rect is ready for confirmation
    drawing_completed = pyqtSignal()  # drawing finished

    # Tool modes
    MODE_VIEW = "view"
    MODE_CROP = "crop"
    MODE_DRAW = "draw"
    MODE_ERASER = "eraser"

    # Available brush sizes (7 sizes)
    BRUSH_SIZES = [1, 2, 4, 8, 12, 16, 32]

    # Available colors (6 colors)
    DRAW_COLORS = [
        QColor(255, 0, 0),      # Red
        QColor(0, 255, 0),      # Green
        QColor(0, 0, 255),      # Blue
        QColor(255, 255, 0),    # Yellow
        QColor(255, 0, 255),    # Magenta
        QColor(0, 255, 255),    # Cyan
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_image: np.ndarray = None
        self._display_image: np.ndarray = None  # Image with drawings
        _original_pixmap: QPixmap = None
        _scaled_pixmap: QPixmap = None
        self._scale_factor = 1.0
        self._min_scale = 0.1
        self._max_scale = 10.0

        # Tool mode
        self._mode = self.MODE_VIEW
        self._is_drawing = False
        self._is_cropping = False
        self._last_point = None
        self._crop_start = None
        self._crop_rect = None
        self._crop_rect_final = None  # Confirmed crop rect
        self._is_moving_crop = False
        self._crop_move_start = None
        self._is_resizing_crop = False
        self._resize_handle = None  # Which handle is being dragged
        self._resize_start_rect = None
        self._resize_start_pos = None

        # Drawing settings
        self._brush_size_index = 2  # Default to 4px
        self._color_index = 0  # Default to red
        self._eraser_size = 16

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
        self.scroll_area.setWidgetResizable(False)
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

        # Container widget for centering
        self.container = QWidget()
        self.container.setStyleSheet("background-color: #2d2d2d;")
        self.container_layout = QHBoxLayout(self.container)
        self.container_layout.setContentsMargins(0, 0, 0, 0)
        self.container_layout.setSpacing(0)

        # Image label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("""
            QLabel {
                background-color: #2d2d2d;
                color: #888888;
                font-size: 16px;
            }
        """)
        self.image_label.setText(_("No image loaded"))

        self.image_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.container_layout.addWidget(self.image_label)
        self.scroll_area.setWidget(self.container)
        layout.addWidget(self.scroll_area)

        # Crop control buttons (floating in top-right corner)
        self._setup_crop_buttons()

        # Enable mouse tracking
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self._on_mouse_press
        self.image_label.mouseMoveEvent = self._on_mouse_move
        self.image_label.mouseReleaseEvent = self._on_mouse_release

    def _setup_crop_buttons(self):
        """Setup crop confirm/cancel buttons floating on the image."""
        from PyQt6.QtWidgets import QPushButton, QHBoxLayout

        # Container for buttons
        self.crop_buttons_container = QWidget(self.scroll_area.viewport())
        self.crop_buttons_container.setStyleSheet("""
            QWidget {
                background-color: rgba(45, 45, 45, 200);
                border-radius: 6px;
                padding: 4px;
            }
        """)

        btn_layout = QHBoxLayout(self.crop_buttons_container)
        btn_layout.setContentsMargins(4, 4, 4, 4)
        btn_layout.setSpacing(8)

        # Confirm button
        self.crop_confirm_btn = QPushButton(_("Confirm Crop"))
        self.crop_confirm_btn.setFixedSize(90, 28)
        self.crop_confirm_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                border: 1px solid #388E3C;
                border-radius: 4px;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:disabled { background-color: #777777; color: #aaaaaa; }
        """)
        self.crop_confirm_btn.setEnabled(False)

        # Cancel button
        self.crop_cancel_btn = QPushButton(_("Cancel Crop"))
        self.crop_cancel_btn.setFixedSize(90, 28)
        self.crop_cancel_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                font-weight: bold;
                border: 1px solid #d32f2f;
                border-radius: 4px;
            }
            QPushButton:hover { background-color: #da190b; }
        """)

        btn_layout.addWidget(self.crop_confirm_btn)
        btn_layout.addWidget(self.crop_cancel_btn)

        self.crop_buttons_container.setVisible(False)

    def update_crop_buttons_position(self):
        """Update the position of crop buttons to top-right corner."""
        if self.crop_buttons_container:
            # Position at top-right corner of viewport
            viewport = self.scroll_area.viewport()
            margin = 10
            x = viewport.width() - self.crop_buttons_container.width() - margin
            y = margin
            self.crop_buttons_container.move(x, y)

    def show_crop_buttons(self, show: bool):
        """Show or hide crop buttons."""
        if self.crop_buttons_container:
            self.crop_buttons_container.setVisible(show)
            if show:
                self.update_crop_buttons_position()

    def set_crop_confirm_enabled(self, enabled: bool):
        """Enable or disable confirm button."""
        if self.crop_confirm_btn:
            self.crop_confirm_btn.setEnabled(enabled)

    def set_image(self, image: np.ndarray):
        """Set the current image to display."""
        if image is None:
            return

        self._current_image = image.copy()
        self._display_image = image.copy()
        self._convert_to_pixmap()
        self._update_display()
        self.image_label.setText("")

    def get_image(self) -> np.ndarray:
        """Get the current image (with drawings)."""
        if self._display_image is not None:
            return self._display_image.copy()
        return self._current_image.copy() if self._current_image is not None else None

    def _convert_to_pixmap(self):
        """Convert OpenCV image to QPixmap."""
        if self._current_image is None:
            return

        image = self._display_image if self._display_image is not None else self._current_image

        # Ensure image data is contiguous
        if not image.flags['C_CONTIGUOUS']:
            image = np.ascontiguousarray(image)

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
                # Ensure contiguous after color conversion
                if not rgb_image.flags['C_CONTIGUOUS']:
                    rgb_image = np.ascontiguousarray(rgb_image)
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

        # Update label size
        self.image_label.setPixmap(self._scaled_pixmap)
        self.image_label.setFixedSize(self._scaled_pixmap.size())

        # Container should be at least as large as the scaled image
        # but also at least as large as the scroll area viewport for centering
        viewport_size = self.scroll_area.viewport().size()
        container_width = max(self._scaled_pixmap.width(), viewport_size.width())
        container_height = max(self._scaled_pixmap.height(), viewport_size.height())
        self.container.setFixedSize(container_width, container_height)

    def _on_mouse_press(self, event):
        """Handle mouse press events."""
        if self._current_image is None:
            return

        pos = self._get_image_coords(event.pos())
        if pos is None:
            return

        # Emit image clicked signal for all modes (including view mode)
        self.image_clicked.emit(pos.x(), pos.y())

        if self._mode == self.MODE_DRAW:
            self._is_drawing = True
            self._last_point = pos
            self._draw_at(pos, pos)
        elif self._mode == self.MODE_ERASER:
            self._is_drawing = True
            self._last_point = pos
            self._erase_at(pos)
        elif self._mode == self.MODE_CROP:
            handle = self._get_resize_handle(pos)
            if handle and handle != "inside":
                # Resizing crop rect
                self._is_resizing_crop = True
                self._resize_handle = handle
                self._resize_start_rect = QRect(self._crop_rect_final)
                self._resize_start_pos = pos
            elif handle == "inside":
                # Moving existing crop rect
                self._is_moving_crop = True
                self._crop_move_start = pos
            else:
                # Creating new crop rect
                self._is_cropping = True
                self._crop_start = pos
                self._crop_rect = None
                self._crop_rect_final = None

    def _on_mouse_move(self, event):
        """Handle mouse move events."""
        if self._current_image is None:
            return

        pos = self._get_image_coords(event.pos())
        if pos is None:
            return

        if self._mode == self.MODE_DRAW and self._is_drawing:
            if self._last_point:
                self._draw_line(self._last_point, pos)
            self._last_point = pos
        elif self._mode == self.MODE_ERASER and self._is_drawing:
            if self._last_point:
                self._erase_line(self._last_point, pos)
            else:
                self._erase_at(pos)
            self._last_point = pos
        elif self._mode == self.MODE_CROP and self._is_cropping:
            self._crop_rect = QRect(self._crop_start, pos).normalized()
            self._crop_rect_final = None  # Reset final rect when drawing
            self._update_crop_preview()
        elif self._mode == self.MODE_CROP and self._is_resizing_crop and self._crop_rect_final:
            # Resize the crop rect
            dx = pos.x() - self._resize_start_pos.x()
            dy = pos.y() - self._resize_start_pos.y()
            new_rect = QRect(self._resize_start_rect)

            img_h, img_w = self._current_image.shape[:2]

            if "left" in self._resize_handle:
                new_rect.setLeft(min(max(self._resize_start_rect.left() + dx, 0), new_rect.right() - 10))
            if "right" in self._resize_handle:
                new_rect.setRight(max(min(self._resize_start_rect.right() + dx, img_w), new_rect.left() + 10))
            if "top" in self._resize_handle:
                new_rect.setTop(min(max(self._resize_start_rect.top() + dy, 0), new_rect.bottom() - 10))
            if "bottom" in self._resize_handle:
                new_rect.setBottom(max(min(self._resize_start_rect.bottom() + dy, img_h), new_rect.top() + 10))

            self._crop_rect = new_rect.normalized()
            self._update_crop_preview()
        elif self._mode == self.MODE_CROP and self._is_moving_crop and self._crop_rect_final:
            # Move the crop rect
            dx = pos.x() - self._crop_move_start.x()
            dy = pos.y() - self._crop_move_start.y()
            new_rect = QRect(
                self._crop_rect_final.left() + dx,
                self._crop_rect_final.top() + dy,
                self._crop_rect_final.width(),
                self._crop_rect_final.height()
            )
            # Keep within image bounds
            img_h, img_w = self._current_image.shape[:2]
            if new_rect.left() < 0:
                new_rect.moveLeft(0)
            if new_rect.top() < 0:
                new_rect.moveTop(0)
            if new_rect.right() > img_w:
                new_rect.moveRight(img_w)
            if new_rect.bottom() > img_h:
                new_rect.moveBottom(img_h)
            self._crop_rect = new_rect
            self._update_crop_preview()
        elif self._mode == self.MODE_CROP and not (self._is_cropping or self._is_moving_crop or self._is_resizing_crop):
            # Update cursor based on position
            if self._crop_rect_final:
                handle = self._get_resize_handle(pos)
                self._update_cursor(handle)

    def _on_mouse_release(self, event):
        """Handle mouse release events."""
        if self._mode == self.MODE_DRAW:
            self._is_drawing = False
            self._last_point = None
            self._convert_to_pixmap()
            self._update_display()
            self.drawing_completed.emit()
        elif self._mode == self.MODE_ERASER:
            self._is_drawing = False
            self._last_point = None
            self._convert_to_pixmap()
            self._update_display()
            self.drawing_completed.emit()
        elif self._mode == self.MODE_CROP:
            self._is_cropping = False
            self._is_moving_crop = False
            self._is_resizing_crop = False
            if self._crop_rect and self._crop_rect.width() > 10 and self._crop_rect.height() > 10:
                self._crop_rect_final = QRect(self._crop_rect)
                self._update_crop_preview()  # Show final rect with handles
                self.crop_rect_ready.emit()

    def _get_image_coords(self, pos) -> QPoint:
        """Convert label coordinates to image coordinates."""
        if self._scaled_pixmap is None or self._scaled_pixmap.isNull():
            return None

        # Calculate offset due to centering
        label_width = self.image_label.width()
        label_height = self.image_label.height()
        pixmap_width = self._scaled_pixmap.width()
        pixmap_height = self._scaled_pixmap.height()

        offset_x = (label_width - pixmap_width) // 2
        offset_y = (label_height - pixmap_height) // 2

        # Adjust for offset and scale
        x = (pos.x() - offset_x) / self._scale_factor
        y = (pos.y() - offset_y) / self._scale_factor

        # Check bounds
        img_h, img_w = self._display_image.shape[:2]
        if 0 <= x < img_w and 0 <= y < img_h:
            return QPoint(int(x), int(y))
        return None

    def _draw_at(self, pos1, pos2):
        """Draw at a specific position."""
        if self._display_image is None:
            return

        color = self.DRAW_COLORS[self._color_index]
        size = self.BRUSH_SIZES[self._brush_size_index]

        # Convert QColor to BGR
        bgr_color = (color.blue(), color.green(), color.red())

        cv2.circle(self._display_image, (pos1.x(), pos1.y()), size // 2, bgr_color, -1)
        self._update_image_display()

    def _draw_line(self, start, end):
        """Draw a line between two points."""
        if self._display_image is None:
            return

        color = self.DRAW_COLORS[self._color_index]
        size = self.BRUSH_SIZES[self._brush_size_index]

        # Convert QColor to BGR
        bgr_color = (color.blue(), color.green(), color.red())

        cv2.line(self._display_image, (start.x(), start.y()), (end.x(), end.y()),
                 bgr_color, size, cv2.LINE_AA)
        self._update_image_display()

    def _erase_at(self, pos):
        """Erase at a specific position (restore from original)."""
        if self._display_image is None or self._current_image is None:
            return

        size = self._eraser_size
        x, y = pos.x(), pos.y()

        # Define erase region
        x1 = max(0, x - size // 2)
        y1 = max(0, y - size // 2)
        x2 = min(self._current_image.shape[1], x + size // 2 + 1)
        y2 = min(self._current_image.shape[0], y + size // 2 + 1)

        # Restore from original image
        self._display_image[y1:y2, x1:x2] = self._current_image[y1:y2, x1:x2]
        self._update_image_display()

    def _erase_line(self, start, end):
        """Erase along a line between two points."""
        if self._display_image is None or self._current_image is None:
            return

        size = self._eraser_size
        x1, y1 = start.x(), start.y()
        x2, y2 = end.x(), end.y()

        # Calculate line points
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy

        while True:
            # Erase at current position
            ex1 = max(0, x1 - size // 2)
            ey1 = max(0, y1 - size // 2)
            ex2 = min(self._current_image.shape[1], x1 + size // 2 + 1)
            ey2 = min(self._current_image.shape[0], y1 + size // 2 + 1)
            self._display_image[ey1:ey2, ex1:ex2] = self._current_image[ey1:ey2, ex1:ex2]

            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy

        self._update_image_display()

    def _update_image_display(self):
        """Update display after drawing."""
        # Convert current display image to pixmap
        image = self._display_image
        if not image.flags['C_CONTIGUOUS']:
            image = np.ascontiguousarray(image)

        if len(image.shape) == 2:  # Grayscale
            height, width = image.shape
            bytes_per_line = width
            q_image = QImage(image.data, width, height, bytes_per_line,
                            QImage.Format.Format_Grayscale8)
        else:  # Color
            height, width, channels = image.shape
            if channels == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                if not rgb_image.flags['C_CONTIGUOUS']:
                    rgb_image = np.ascontiguousarray(rgb_image)
                bytes_per_line = channels * width
                q_image = QImage(rgb_image.data, width, height, bytes_per_line,
                                QImage.Format.Format_RGB888)
            else:
                bytes_per_line = channels * width
                q_image = QImage(image.data, width, height, bytes_per_line,
                                QImage.Format.Format_ARGB32)

        self._original_pixmap = QPixmap.fromImage(q_image)
        self._update_display()

    def _update_crop_preview(self):
        """Update crop rectangle preview."""
        # Use current crop_rect during dragging, otherwise use final
        rect = self._crop_rect if self._crop_rect else self._crop_rect_final
        if rect is None:
            return

        # Create a copy with crop overlay
        display_copy = self._display_image.copy()

        # Draw rectangle
        x1, y1 = rect.left(), rect.top()
        x2, y2 = rect.right(), rect.bottom()

        cv2.rectangle(display_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw resize handles if final
        if self._crop_rect_final:
            handle_size = 10
            half_size = handle_size // 2

            # 4 corners
            corners = [
                (x1, y1, "top_left"),
                (x2, y1, "top_right"),
                (x1, y2, "bottom_left"),
                (x2, y2, "bottom_right")
            ]
            for cx, cy, name in corners:
                # Highlight active handle
                color = (0, 255, 255) if self._resize_handle == name else (0, 255, 0)
                cv2.rectangle(display_copy,
                            (cx - half_size, cy - half_size),
                            (cx + half_size, cy + half_size),
                            color, -1)
                cv2.rectangle(display_copy,
                            (cx - half_size, cy - half_size),
                            (cx + half_size, cy + half_size),
                            (255, 255, 255), 1)

            # 4 edges (midpoints)
            edges = [
                ((x1 + x2) // 2, y1, "top"),
                ((x1 + x2) // 2, y2, "bottom"),
                (x1, (y1 + y2) // 2, "left"),
                (x2, (y1 + y2) // 2, "right")
            ]
            for cx, cy, name in edges:
                # Highlight active handle
                color = (0, 255, 255) if self._resize_handle == name else (0, 200, 0)
                cv2.rectangle(display_copy,
                            (cx - half_size, cy - half_size),
                            (cx + half_size, cy + half_size),
                            color, -1)
                cv2.rectangle(display_copy,
                            (cx - half_size, cy - half_size),
                            (cx + half_size, cy + half_size),
                            (255, 255, 255), 1)

        # Update display
        if not display_copy.flags['C_CONTIGUOUS']:
            display_copy = np.ascontiguousarray(display_copy)

        if len(display_copy.shape) == 2:
            height, width = display_copy.shape
            bytes_per_line = width
            q_image = QImage(display_copy.data, width, height, bytes_per_line,
                            QImage.Format.Format_Grayscale8)
        else:
            height, width, channels = display_copy.shape
            if channels == 3:
                rgb_image = cv2.cvtColor(display_copy, cv2.COLOR_BGR2RGB)
                if not rgb_image.flags['C_CONTIGUOUS']:
                    rgb_image = np.ascontiguousarray(rgb_image)
                bytes_per_line = channels * width
                q_image = QImage(rgb_image.data, width, height, bytes_per_line,
                                QImage.Format.Format_RGB888)
            else:
                bytes_per_line = channels * width
                q_image = QImage(display_copy.data, width, height, bytes_per_line,
                                QImage.Format.Format_ARGB32)

        self._original_pixmap = QPixmap.fromImage(q_image)
        self._update_display()

    def set_mode(self, mode: str):
        """Set the current tool mode."""
        self._mode = mode
        if mode == self.MODE_DRAW:
            self.image_label.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        elif mode == self.MODE_ERASER:
            self.image_label.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        elif mode == self.MODE_CROP:
            self.image_label.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.image_label.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    def _get_resize_handle(self, pos: QPoint) -> str:
        """Get which resize handle is at position. Returns None if not on a handle."""
        if self._crop_rect_final is None:
            return None

        rect = self._crop_rect_final
        handle_size = 12  # Detection area size
        half_size = handle_size // 2

        x, y = pos.x(), pos.y()

        # Check 4 corners
        if abs(x - rect.left()) <= half_size and abs(y - rect.top()) <= half_size:
            return "top_left"
        if abs(x - rect.right()) <= half_size and abs(y - rect.top()) <= half_size:
            return "top_right"
        if abs(x - rect.left()) <= half_size and abs(y - rect.bottom()) <= half_size:
            return "bottom_left"
        if abs(x - rect.right()) <= half_size and abs(y - rect.bottom()) <= half_size:
            return "bottom_right"

        # Check 4 edges
        if abs(x - rect.left()) <= half_size and rect.top() < y < rect.bottom():
            return "left"
        if abs(x - rect.right()) <= half_size and rect.top() < y < rect.bottom():
            return "right"
        if abs(y - rect.top()) <= half_size and rect.left() < x < rect.right():
            return "top"
        if abs(y - rect.bottom()) <= half_size and rect.left() < x < rect.right():
            return "bottom"

        # Check if inside rect (for moving)
        if rect.contains(pos.x(), pos.y()):
            return "inside"

        return None

    def _update_cursor(self, handle: str):
        """Update cursor based on resize handle."""
        if handle in ("top_left", "bottom_right"):
            self.image_label.setCursor(QCursor(Qt.CursorShape.SizeFDiagCursor))
        elif handle in ("top_right", "bottom_left"):
            self.image_label.setCursor(QCursor(Qt.CursorShape.SizeBDiagCursor))
        elif handle in ("left", "right"):
            self.image_label.setCursor(QCursor(Qt.CursorShape.SizeHorCursor))
        elif handle in ("top", "bottom"):
            self.image_label.setCursor(QCursor(Qt.CursorShape.SizeVerCursor))
        elif handle == "inside":
            self.image_label.setCursor(QCursor(Qt.CursorShape.SizeAllCursor))
        else:
            self.image_label.setCursor(QCursor(Qt.CursorShape.CrossCursor))

    def get_mode(self) -> str:
        """Get current tool mode."""
        return self._mode

    def set_brush_size(self, index: int):
        """Set brush size by index (0-6)."""
        if 0 <= index < len(self.BRUSH_SIZES):
            self._brush_size_index = index

    def get_brush_size(self) -> int:
        """Get current brush size."""
        return self.BRUSH_SIZES[self._brush_size_index]

    def set_color(self, index: int):
        """Set drawing color by index (0-5)."""
        if 0 <= index < len(self.DRAW_COLORS):
            self._color_index = index

    def get_color(self) -> QColor:
        """Get current drawing color."""
        return self.DRAW_COLORS[self._color_index]

    def set_custom_color(self, color: QColor):
        """Set a custom drawing color."""
        self.DRAW_COLORS[self._color_index] = color

    def set_eraser_size(self, size: int):
        """Set eraser size."""
        self._eraser_size = size

    def apply_crop(self):
        """Apply the confirmed crop to the image."""
        if self._current_image is None or self._crop_rect_final is None:
            return

        crop_rect = self._crop_rect_final
        x1 = max(0, crop_rect.left())
        y1 = max(0, crop_rect.top())
        x2 = min(self._current_image.shape[1], crop_rect.right())
        y2 = min(self._current_image.shape[0], crop_rect.bottom())

        if x2 > x1 and y2 > y1:
            self._current_image = self._current_image[y1:y2, x1:x2]
            self._display_image = self._current_image.copy()
            self._crop_rect = None
            self._crop_rect_final = None
            self._convert_to_pixmap()
            self._update_display()
            self.crop_completed.emit(crop_rect)

    def cancel_crop(self):
        """Cancel the current crop operation."""
        self._crop_rect = None
        self._crop_rect_final = None
        self._is_cropping = False
        self._is_moving_crop = False
        self._is_resizing_crop = False
        self._resize_handle = None
        self._update_image_display()

    def clear_drawings(self):
        """Clear all drawings and reset to original image."""
        if self._current_image is not None:
            self._display_image = self._current_image.copy()
            self._convert_to_pixmap()
            self._update_display()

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
        self._display_image = None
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
