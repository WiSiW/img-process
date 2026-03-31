"""
Image detail dialog for showing detailed information about a history node.
"""
import cv2
import numpy as np
from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QSplitter, QTextEdit
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt

from core.history_manager import HistoryNode
from translations.i18n import _


class ImageDetailDialog(QDialog):
    """Dialog showing detailed view of an image."""

    def __init__(self, node: HistoryNode, parent=None):
        super().__init__(parent)
        self.node = node
        self.setWindowTitle(f"{_('Image Detail')} - {_(node.operation_name)}")
        self.setMinimumSize(800, 600)
        self._setup_ui()

    def _setup_ui(self):
        """Setup the dialog UI."""
        self.setStyleSheet("""
            QDialog {
                background-color: #2d2d2d;
            }
            QLabel {
                color: #cccccc;
            }
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #5aa0e9;
            }
            QTextEdit {
                background-color: #3d3d3d;
                color: #cccccc;
                border: 1px solid #505050;
                border-radius: 4px;
                font-family: monospace;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        # Info header
        header_layout = QHBoxLayout()

        info_text = f"""
        <b style="color: #4a90d9; font-size: 16px;">{_(self.node.operation_name)}</b><br>
        <span style="color: #888888;">{self.node.description}</span><br>
        <span style="color: #666666; font-size: 11px;">{_('Timestamp')}: {self.node.timestamp}</span>
        """
        info_label = QLabel(info_text)
        info_label.setStyleSheet("color: #cccccc;")
        header_layout.addWidget(info_label)
        header_layout.addStretch()

        # Image dimensions
        h, w = self.node.image.shape[:2]
        channels = self.node.image.shape[2] if len(self.node.image.shape) > 2 else 1
        dims_label = QLabel(f"{w} x {h} {_('pixels')}\n{channels} {_('channel')}{'s' if channels > 1 else ''}")
        dims_label.setStyleSheet("color: #888888; font-size: 11px; text-align: right;")
        dims_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        header_layout.addWidget(dims_label)

        layout.addLayout(header_layout)

        # Image display
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Image view
        image_container = QLabel()
        image_container.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_container.setStyleSheet("background-color: #1a1a1a; border-radius: 4px;")
        self._display_image(image_container)
        splitter.addWidget(image_container)

        # Image statistics/info panel
        info_panel = QWidget()
        info_panel_layout = QVBoxLayout(info_panel)
        info_panel_layout.setContentsMargins(10, 0, 0, 0)

        stats_label = QLabel(f"<b>{_('Image Statistics')}</b>")
        stats_label.setStyleSheet("color: #4a90d9; font-size: 14px;")
        info_panel_layout.addWidget(stats_label)

        # Calculate statistics
        img = self.node.image
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        stats_text = f"""
{_('Mean')}: {np.mean(img):.2f}
{_('Std Dev')}: {np.std(img):.2f}
{_('Min')}: {np.min(img)}
{_('Max')}: {np.max(img)}
{_('Median')}: {np.median(img):.2f}

{_('Data Type')}: {img.dtype}
{_('Shape')}: {img.shape}
{_('Memory')}: {img.nbytes / 1024:.2f} KB
"""
        stats_edit = QTextEdit()
        stats_edit.setPlainText(stats_text)
        stats_edit.setReadOnly(True)
        stats_edit.setMaximumHeight(200)
        info_panel_layout.addWidget(stats_edit)

        # Operation description
        desc_label = QLabel(f"<b>{_('Operation Details')}</b>")
        desc_label.setStyleSheet("color: #4a90d9; font-size: 14px; margin-top: 10px;")
        info_panel_layout.addWidget(desc_label)

        desc_edit = QTextEdit()
        desc_edit.setPlainText(self.node.description)
        desc_edit.setReadOnly(True)
        desc_edit.setMaximumHeight(100)
        info_panel_layout.addWidget(desc_edit)

        info_panel_layout.addStretch()
        splitter.addWidget(info_panel)
        splitter.setSizes([600, 200])

        layout.addWidget(splitter)

        # Close button
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        close_btn = QPushButton(_("Close"))
        close_btn.clicked.connect(self.accept)
        button_layout.addWidget(close_btn)
        layout.addLayout(button_layout)

    def _display_image(self, label: QLabel):
        """Display the image in the label."""
        image = self.node.image

        # Convert to RGB
        if len(image.shape) == 2:
            display_img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            display_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        height, width = display_img.shape[:2]

        # Scale to fit dialog while maintaining aspect ratio
        max_width = 600
        max_height = 450

        scale = min(max_width / width, max_height / height, 1.0)
        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = cv2.resize(display_img, (new_width, new_height))

        # Create QImage and QPixmap
        bytes_per_line = 3 * new_width
        q_image = QImage(resized.data, new_width, new_height,
                        bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        label.setPixmap(pixmap)
        label.setFixedSize(new_width, new_height)
