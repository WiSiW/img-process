"""
Dialogs for viewing image processing history.
"""
import cv2
import numpy as np
from datetime import datetime
from typing import List, Optional, Callable

from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                             QPushButton, QScrollArea, QWidget, QFrame,
                             QSizePolicy, QMessageBox, QGraphicsDropShadowEffect,
                             QSplitter, QTextEdit)
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QFont, QPen, QBrush
from PyQt6.QtCore import Qt, QSize, pyqtSignal, QRect, QPoint

from core.history_manager import HistoryNode, HistoryManager
from translations.i18n import _, t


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


class HistoryFlowWidget(QWidget):
    """Widget displaying the history as a flow chart."""

    node_selected = pyqtSignal(object)  # Emits the selected HistoryNode

    def __init__(self, history_manager: HistoryManager, parent=None):
        super().__init__(parent)
        self.history_manager = history_manager
        self.thumbnail_widgets: List[HistoryThumbnailWidget] = []
        self._setup_ui()

    def _setup_ui(self):
        """Setup the scrollable flow view."""
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)

        # Scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setStyleSheet("""
            QScrollArea {
                background-color: #2d2d2d;
                border: none;
            }
        """)

        # Container widget
        self.container = QWidget()
        self.flow_layout = QHBoxLayout(self.container)
        self.flow_layout.setSpacing(20)
        self.flow_layout.setContentsMargins(20, 20, 20, 20)
        self.flow_layout.addStretch()

        scroll.setWidget(self.container)
        self.main_layout.addWidget(scroll)

        self.refresh()

    def refresh(self):
        """Refresh the flow view."""
        # Clear existing widgets
        for widget in self.thumbnail_widgets:
            widget.deleteLater()
        self.thumbnail_widgets.clear()

        # Remove all items from layout except stretch
        while self.flow_layout.count() > 1:
            item = self.flow_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        # Get history path
        path = self.history_manager.get_history_path()
        current = self.history_manager.current

        # Create thumbnails for each node
        for i, node in enumerate(path):
            is_current = (node == current)

            # Add arrow if not first
            if i > 0:
                arrow_label = QLabel("→")
                arrow_label.setStyleSheet("""
                    QLabel {
                        color: #888888;
                        font-size: 24px;
                        font-weight: bold;
                    }
                """)
                self.flow_layout.insertWidget(self.flow_layout.count() - 1, arrow_label)

            # Add node transition info
            if i > 0:
                transition = QLabel(_(node.operation_name))
                transition.setStyleSheet("""
                    QLabel {
                        color: #aaaaaa;
                        font-size: 10px;
                        font-style: italic;
                        padding: 4px;
                        background-color: #3d3d3d;
                        border-radius: 4px;
                    }
                """)
                transition.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.flow_layout.insertWidget(self.flow_layout.count() - 1, transition)

            # Create thumbnail widget
            thumb = HistoryThumbnailWidget(node, i, is_current)
            thumb.clicked.connect(self._on_node_clicked)
            self.thumbnail_widgets.append(thumb)
            self.flow_layout.insertWidget(self.flow_layout.count() - 1, thumb)

    def _on_node_clicked(self, node: HistoryNode):
        """Handle node click."""
        self.node_selected.emit(node)

    def update_current(self):
        """Update which node is marked as current."""
        current = self.history_manager.current
        for thumb in self.thumbnail_widgets:
            thumb.set_current(thumb.node == current)


class HistoryTreeWidget(QWidget):
    """Widget displaying the complete history tree (all branches)."""

    node_selected = pyqtSignal(object)  # Emits the selected HistoryNode

    def __init__(self, history_manager: HistoryManager, parent=None):
        super().__init__(parent)
        self.history_manager = history_manager
        self._setup_ui()

    def _setup_ui(self):
        """Setup the tree view."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("""
            QScrollArea {
                background-color: #2d2d2d;
                border: none;
            }
        """)

        # Tree container
        self.tree_container = QWidget()
        self.tree_layout = QVBoxLayout(self.tree_container)
        self.tree_layout.setSpacing(10)
        self.tree_layout.setContentsMargins(10, 10, 10, 10)
        self.tree_layout.addStretch()

        scroll.setWidget(self.tree_container)
        layout.addWidget(scroll)

        self.refresh()

    def refresh(self):
        """Refresh the tree view."""
        # Clear existing
        while self.tree_layout.count() > 1:
            item = self.tree_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        # Get all nodes
        nodes = self.history_manager.get_all_branches()
        current = self.history_manager.current

        # Build tree structure
        if self.history_manager.root:
            self._add_node_to_tree(self.history_manager.root, 0, current)

    def _add_node_to_tree(self, node: HistoryNode, depth: int, current: HistoryNode):
        """Recursively add nodes to tree."""
        # Create node widget
        node_widget = self._create_node_widget(node, depth, node == current)
        self.tree_layout.insertWidget(self.tree_layout.count() - 1, node_widget)

        # Add children
        for child in node.children:
            self._add_node_to_tree(child, depth + 1, current)

    def _create_node_widget(self, node: HistoryNode, depth: int, is_current: bool) -> QWidget:
        """Create a widget for a tree node."""
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(depth * 30, 5, 10, 5)

        # Indentation indicator
        if depth > 0:
            indent = QLabel("└─")
            indent.setStyleSheet("color: #666666;")
            layout.addWidget(indent)

        # Info
        info = QLabel(f"{_(node.operation_name)} • {node.timestamp}")
        info.setStyleSheet(f"""
            QLabel {{
                color: {'#4a90d9' if is_current else '#cccccc'};
                font-weight: {'bold' if is_current else 'normal'};
                font-size: 12px;
                padding: 8px;
                background-color: {'#3d3d3d' if is_current else '#2d2d2d'};
                border-radius: 4px;
            }}
        """)
        layout.addWidget(info)
        layout.addStretch()

        # Make clickable
        widget.setCursor(Qt.CursorShape.PointingHandCursor)
        widget.mousePressEvent = lambda e, n=node: self.node_selected.emit(n)

        return widget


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
        image_container = QWidget()
        image_layout = QVBoxLayout(image_container)
        image_layout.setContentsMargins(0, 0, 0, 0)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #1a1a1a; border-radius: 4px;")
        self._display_image()
        image_layout.addWidget(self.image_label)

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

    def _display_image(self):
        """Display the image in the dialog."""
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

        self.image_label.setPixmap(pixmap)
        self.image_label.setFixedSize(new_width, new_height)


class HistoryViewerDialog(QDialog):
    """Dialog for viewing image processing history."""

    history_node_selected = pyqtSignal(object)  # Emits selected HistoryNode

    def __init__(self, history_manager: HistoryManager, parent=None):
        super().__init__(parent)
        self.history_manager = history_manager
        self.setWindowTitle(_("Processing History"))
        self.setMinimumSize(900, 500)
        self._setup_ui()

        # Connect to history changes
        self.history_manager.register_observer(self.refresh)

    def closeEvent(self, event):
        """Clean up when closing."""
        self.history_manager.unregister_observer(self.refresh)
        super().closeEvent(event)

    def _setup_ui(self):
        """Setup the dialog UI."""
        self.setStyleSheet("""
            QDialog {
                background-color: #2d2d2d;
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
            QPushButton:disabled {
                background-color: #3d3d3d;
                color: #888888;
            }
            QLabel {
                color: #cccccc;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        # Title
        title = QLabel(f"<b style='color: #4a90d9; font-size: 18px;'>{_('Processing History')}</b>")
        title.setStyleSheet("color: #cccccc; margin-bottom: 10px;")
        layout.addWidget(title)

        # Instructions
        instructions = QLabel(_("Click on any image to view details. The highlighted image is the current state."))
        instructions.setStyleSheet("color: #888888; font-size: 11px; margin-bottom: 10px;")
        layout.addWidget(instructions)

        # Flow view
        self.flow_widget = HistoryFlowWidget(self.history_manager)
        self.flow_widget.node_selected.connect(self._on_node_selected)
        layout.addWidget(self.flow_widget)

        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.view_tree_btn = QPushButton(_("View Tree"))
        self.view_tree_btn.clicked.connect(self._show_tree_view)
        button_layout.addWidget(self.view_tree_btn)

        close_btn = QPushButton(_("Close"))
        close_btn.clicked.connect(self.accept)
        button_layout.addWidget(close_btn)

        layout.addLayout(button_layout)

    def refresh(self):
        """Refresh the history view."""
        self.flow_widget.refresh()

    def _on_node_selected(self, node: HistoryNode):
        """Handle node selection from flow view."""
        # Show detail dialog
        detail_dialog = ImageDetailDialog(node, self)
        detail_dialog.exec()

    def _show_tree_view(self):
        """Show tree view dialog."""
        tree_dialog = QDialog(self)
        tree_dialog.setWindowTitle(_("History Tree View"))
        tree_dialog.setMinimumSize(600, 400)
        tree_dialog.setStyleSheet("""
            QDialog {
                background-color: #2d2d2d;
            }
        """)

        layout = QVBoxLayout(tree_dialog)
        tree_widget = HistoryTreeWidget(self.history_manager)
        tree_widget.node_selected.connect(lambda node: self._on_node_selected(node))
        layout.addWidget(tree_widget)

        tree_dialog.exec()
