"""
Tree widget for displaying history nodes in a hierarchical view.
"""
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QScrollArea
from PyQt6.QtCore import Qt, pyqtSignal

from core.history_manager import HistoryNode, HistoryManager
from translations.i18n import _


class HistoryTreeWidget(QWidget):
    """Widget displaying the complete history tree (all branches) - simplified list view."""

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
            indent = QLabel("┌─")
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
