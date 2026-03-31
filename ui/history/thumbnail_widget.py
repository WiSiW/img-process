"""
History thumbnail widget for displaying operation nodes.
"""
import cv2
import numpy as np
from PyQt6.QtWidgets import QFrame, QVBoxLayout, QLabel
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt, pyqtSignal

from core.history_manager import HistoryNode
from translations.i18n import _


class HistoryThumbnailWidget(QFrame):
    """Widget displaying a thumbnail of a history node with operation info."""

    clicked = pyqtSignal(object)  # Emits the HistoryNode

    def __init__(self, node: HistoryNode, index: int, is_current: bool = False, parent=None):
        super().__init__(parent)
        self.node = node
        self.index = index
        self.is_current = is_current
        self.setFixedSize(180, 220)
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._setup_ui()
        self._create_thumbnail()
        self._update_style()

    def _setup_ui(self):
        """Setup the UI layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Thumbnail label
        self.thumb_label = QLabel()
        self.thumb_label.setFixedSize(160, 120)
        self.thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb_label.setStyleSheet("background-color: #3a3a3a; border-radius: 4px;")
        layout.addWidget(self.thumb_label, alignment=Qt.AlignmentFlag.AlignCenter)

        # Operation name
        self.name_label = QLabel(_(self.node.operation_name))
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name_label.setWordWrap(True)
        self.name_label.setStyleSheet("""
            QLabel {
                font-weight: bold;
                font-size: 11px;
                color: #ffffff;
            }
        """)
        layout.addWidget(self.name_label)

        # Description
        desc = self.node.description[:40] + "..." if len(self.node.description) > 40 else self.node.description
        self.desc_label = QLabel(desc)
        self.desc_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet("""
            QLabel {
                font-size: 9px;
                color: #aaaaaa;
            }
        """)
        layout.addWidget(self.desc_label)

        # Timestamp
        self.time_label = QLabel(f"{_('Step')} {self.index + 1} • {self.node.timestamp}")
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.time_label.setStyleSheet("""
            QLabel {
                font-size: 8px;
                color: #888888;
            }
        """)
        layout.addWidget(self.time_label)

    def _create_thumbnail(self):
        """Create thumbnail from the node's image."""
        image = self.node.image

        # Convert to RGB for display
        if len(image.shape) == 2:
            display_img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            display_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Create small thumbnail
        height, width = display_img.shape[:2]
        thumb_width = 160
        thumb_height = int(height * (thumb_width / width))

        if thumb_height > 120:
            thumb_height = 120
            thumb_width = int(width * (thumb_height / height))

        thumbnail = cv2.resize(display_img, (thumb_width, thumb_height))

        # Create QImage and QPixmap
        bytes_per_line = 3 * thumb_width
        q_image = QImage(thumbnail.data, thumb_width, thumb_height,
                        bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        self.thumb_label.setPixmap(pixmap)

    def _update_style(self):
        """Update the widget style based on current state."""
        if self.is_current:
            self.setStyleSheet("""
                HistoryThumbnailWidget {
                    background-color: #4a90d9;
                    border: 2px solid #6ab0f9;
                    border-radius: 8px;
                }
            """)
        else:
            self.setStyleSheet("""
                HistoryThumbnailWidget {
                    background-color: #3d3d3d;
                    border: 1px solid #505050;
                    border-radius: 8px;
                }
                HistoryThumbnailWidget:hover {
                    background-color: #4d4d4d;
                    border: 1px solid #6a6a6a;
                }
            """)

    def set_current(self, is_current: bool):
        """Update the current state."""
        self.is_current = is_current
        self._update_style()

    def mousePressEvent(self, event):
        """Handle mouse press."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.node)
        super().mousePressEvent(event)
