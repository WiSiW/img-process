"""
Advanced history flow widget with connections and parameters.
"""
import cv2
import numpy as np
from typing import List, Optional, Dict, Set, Tuple

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame,
    QScrollArea, QSizePolicy, QGraphicsDropShadowEffect
)
from PyQt6.QtGui import (
    QImage, QPixmap, QPainter, QColor, QPen, QBrush,
    QFont, QFontMetrics
)
from PyQt6.QtCore import Qt, pyqtSignal, QRect, QSize, QPoint

from core.history_manager import HistoryNode, HistoryManager
from translations.i18n import _, t


class HistoryNodeWidget(QFrame):
    """Widget for a history node with enhanced styling."""

    clicked = pyqtSignal(object)  # Emits the HistoryNode

    def __init__(self, node: HistoryNode, index: int, is_current: bool = False,
                 is_on_main_path: bool = False, parent=None):
        super().__init__(parent)
        self.node = node
        self.index = index
        self.is_current = is_current
        self.is_on_main_path = is_on_main_path
        self.setFixedSize(160, 140)
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._setup_ui()
        self._create_thumbnail()
        self._update_style()

    def _setup_ui(self):
        """Setup the UI layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        # Thumbnail label
        self.thumb_label = QLabel()
        self.thumb_label.setFixedSize(140, 80)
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
                font-size: 10px;
                color: #ffffff;
            }
        """)
        layout.addWidget(self.name_label)

        # Step info
        step_text = f"Step {self.index + 1}"
        self.step_label = QLabel(step_text)
        self.step_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.step_label.setStyleSheet("""
            QLabel {
                font-size: 8px;
                color: #888888;
            }
        """)
        layout.addWidget(self.step_label)

    def _create_thumbnail(self):
        """Create thumbnail from the node's image."""
        image = self.node.image

        if len(image.shape) == 2:
            display_img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            display_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        height, width = display_img.shape[:2]
        thumb_width = 140
        thumb_height = int(height * (thumb_width / width))

        if thumb_height > 80:
            thumb_height = 80
            thumb_width = int(width * (thumb_height / height))

        thumbnail = cv2.resize(display_img, (thumb_width, thumb_height))

        bytes_per_line = 3 * thumb_width
        q_image = QImage(thumbnail.data, thumb_width, thumb_height,
                        bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        self.thumb_label.setPixmap(pixmap)

    def _update_style(self):
        """Update the widget style based on state."""
        if self.is_current:
            self.setStyleSheet("""
                HistoryNodeWidget {
                    background-color: #4a90d9;
                    border: 3px solid #6ab0f9;
                    border-radius: 10px;
                }
            """)
        elif self.is_on_main_path:
            self.setStyleSheet("""
                HistoryNodeWidget {
                    background-color: #3d5a7d;
                    border: 2px solid #4a7099;
                    border-radius: 10px;
                }
                HistoryNodeWidget:hover {
                    background-color: #4d6a8d;
                    border: 2px solid #5a80a9;
                }
            """)
        else:
            self.setStyleSheet("""
                HistoryNodeWidget {
                    background-color: #4a4a4a;
                    border: 1px solid #5a5a5a;
                    border-radius: 10px;
                }
                HistoryNodeWidget:hover {
                    background-color: #5a5a5a;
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


class ConnectionLineWidget(QWidget):
    """Widget that draws connection lines between nodes with parameter labels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(40)
        self.connections: List[Tuple[QPoint, QPoint, str]] = []  # (start, end, label)

    def set_connections(self, connections: List[Tuple[QPoint, QPoint, str]]):
        """Set the connections to draw."""
        self.connections = connections
        self.update()

    def paintEvent(self, event):
        """Paint the connection lines."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pen = QPen(QColor("#4a90d9"))
        pen.setWidth(2)
        painter.setPen(pen)

        for start, end, label in self.connections:
            # Draw line
            painter.drawLine(start, end)

            # Draw arrow at end
            angle = np.arctan2(end.y() - start.y(), end.x() - start.x())
            arrow_len = 10
            arrow_angle = np.pi / 6

            arrow_p1 = QPoint(
                int(end.x() - arrow_len * np.cos(angle - arrow_angle)),
                int(end.y() - arrow_len * np.sin(angle - arrow_angle))
            )
            arrow_p2 = QPoint(
                int(end.x() - arrow_len * np.cos(angle + arrow_angle)),
                int(end.y() - arrow_len * np.sin(angle + arrow_angle))
            )

            painter.drawLine(end, arrow_p1)
            painter.drawLine(end, arrow_p2)

            # Draw label if exists
            if label:
                # Calculate mid point
                mid_x = (start.x() + end.x()) // 2
                mid_y = (start.y() + end.y()) // 2

                # Background for label
                font = QFont("Segoe UI", 8)
                painter.setFont(font)
                fm = QFontMetrics(font)
                text_width = fm.horizontalAdvance(label) + 10
                text_height = fm.height() + 4

                rect = QRect(mid_x - text_width // 2, mid_y - text_height // 2,
                           text_width, text_height)

                painter.fillRect(rect, QColor("#3d3d3d"))
                painter.setPen(QPen(QColor("#cccccc")))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
                painter.setPen(pen)


class VerticalFlowWidget(QWidget):
    """Widget displaying history as vertical flow with connections."""

    node_selected = pyqtSignal(object)

    def __init__(self, history_manager: HistoryManager, parent=None):
        super().__init__(parent)
        self.history_manager = history_manager
        self.node_widgets: Dict[int, HistoryNodeWidget] = {}
        self.connection_widget = None
        self._setup_ui()

    def _setup_ui(self):
        """Setup the scrollable flow view."""
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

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

        # Container
        self.container = QWidget()
        self.flow_layout = QVBoxLayout(self.container)
        self.flow_layout.setSpacing(60)  # Space for connections
        self.flow_layout.setContentsMargins(20, 20, 20, 20)
        self.flow_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        scroll.setWidget(self.container)
        self.main_layout.addWidget(scroll)

        self.refresh()

    def refresh(self):
        """Refresh the flow view."""
        # Clear existing
        self.node_widgets.clear()
        while self.flow_layout.count():
            item = self.flow_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not self.history_manager.root:
            return

        # Get main path
        main_path = self.history_manager.get_history_path()
        main_path_set = set(id(n) for n in main_path)

        # Build tree structure
        levels = self._build_tree_levels()

        # Create rows for each level
        for level_idx, level_nodes in enumerate(levels):
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setSpacing(40)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addStretch()

            for i, (node, branch_idx) in enumerate(level_nodes):
                is_current = (node == self.history_manager.current)
                is_on_main_path = id(node) in main_path_set

                widget = HistoryNodeWidget(node, level_idx, is_current, is_on_main_path)
                widget.clicked.connect(self._on_node_clicked)
                self.node_widgets[id(node)] = widget
                row_layout.addWidget(widget)

            row_layout.addStretch()
            self.flow_layout.addWidget(row_widget)

        # Add connections
        self._draw_connections()

    def _build_tree_levels(self) -> List[List[Tuple[HistoryNode, int]]]:
        """Build tree structure organized by levels."""
        if not self.history_manager.root:
            return []

        levels = []
        current_level = [(self.history_manager.root, 0)]

        while current_level:
            levels.append(current_level)
            next_level = []
            for node, branch_idx in current_level:
                for i, child in enumerate(node.children):
                    child_branch = branch_idx + (i * 0.1)  # Offset for visual grouping
                    next_level.append((child, child_branch))
            current_level = next_level

        return levels

    def _draw_connections(self):
        """Draw connection lines between nodes."""
        # This would require knowing widget positions
        # For now, we'll add a connection widget at the end
        pass

    def _on_node_clicked(self, node: HistoryNode):
        """Handle node click."""
        self.node_selected.emit(node)


class EnhancedHistoryFlowWidget(QWidget):
    """Enhanced flow widget with connections and parameters."""

    node_selected = pyqtSignal(object)

    def __init__(self, history_manager: HistoryManager, parent=None):
        super().__init__(parent)
        self.history_manager = history_manager
        self.node_widgets: Dict[int, HistoryNodeWidget] = {}
        self._setup_ui()

    def _setup_ui(self):
        """Setup the scrollable flow view with connections."""
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        # Scroll area
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: #2d2d2d;
                border: none;
            }
        """)

        # Container for all content
        self.container = QWidget()
        self.container_layout = QVBoxLayout(self.container)
        self.container_layout.setSpacing(0)
        self.container_layout.setContentsMargins(20, 20, 20, 20)
        self.container_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.scroll_area.setWidget(self.container)
        self.main_layout.addWidget(self.scroll_area)

        self.refresh()

    def refresh(self):
        """Refresh the flow view with connections."""
        # Clear existing
        self.node_widgets.clear()
        while self.container_layout.count():
            item = self.container_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not self.history_manager.root:
            return

        # Get main path
        main_path = self.history_manager.get_history_path()
        main_path_set = set(id(n) for n in main_path)

        # Build and display tree
        self._add_node_with_connections(
            self.history_manager.root, 0, main_path_set, ""
        )

        self.container.adjustSize()

    def _add_node_with_connections(self, node: HistoryNode, depth: int,
                                    main_path_set: Set[int], parent_desc: str):
        """Recursively add nodes with connection lines."""
        is_current = (node == self.history_manager.current)
        is_on_main_path = id(node) in main_path_set

        # Create node widget
        path = self.history_manager.get_history_path()
        try:
            index = path.index(node)
        except ValueError:
            index = len(path)

        node_widget = HistoryNodeWidget(node, index, is_current, is_on_main_path)
        node_widget.clicked.connect(self._on_node_clicked)
        self.node_widgets[id(node)] = node_widget

        # Container for node with horizontal layout for branches
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setSpacing(40)
        row_layout.setContentsMargins(depth * 50, 10, 10, 10)
        row_layout.addWidget(node_widget)

        # Add description label on connection if exists
        if parent_desc:
            desc_label = QLabel(parent_desc)
            desc_label.setStyleSheet("""
                QLabel {
                    color: #aaaaaa;
                    font-size: 9px;
                    background-color: #3d3d3d;
                    padding: 2px 6px;
                    border-radius: 3px;
                }
            """)
            row_layout.addWidget(desc_label)

        row_layout.addStretch()
        self.container_layout.addWidget(row_widget)

        # Add children
        for i, child in enumerate(node.children):
            # Extract short description for connection
            short_desc = self._get_short_description(child.description)
            self._add_node_with_connections(child, depth + 1, main_path_set, short_desc)

    def _get_short_description(self, desc: str) -> str:
        """Get shortened description for connection label."""
        if not desc:
            return ""

        # Extract key parameters
        if "kernel" in desc.lower():
            import re
            match = re.search(r'kernel[=\s]*(\d+)', desc.lower())
            if match:
                return f"kernel={match.group(1)}"
        if "threshold" in desc.lower():
            import re
            match = re.search(r'threshold[=\s]*(\d+)', desc.lower())
            if match:
                return f"thresh={match.group(1)}"

        # Return first 20 chars
        return desc[:20] + "..." if len(desc) > 20 else desc

    def _on_node_clicked(self, node: HistoryNode):
        """Handle node click."""
        self.node_selected.emit(node)

    def update_current(self):
        """Update which node is marked as current."""
        current = self.history_manager.current
        for node_id, widget in self.node_widgets.items():
            widget.set_current(widget.node == current)


# Backward compatibility
class BranchTreeWidget(EnhancedHistoryFlowWidget):
    """Alias for EnhancedHistoryFlowWidget."""
    pass
