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
        self._selected_node = None
        self._node_widgets = {}  # Store node widgets for selection highlighting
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

        self._node_widgets.clear()

        # Get all nodes
        nodes = self.history_manager.get_all_branches()
        current = self.history_manager.current

        # Build tree structure
        if self.history_manager.root:
            self._add_node_to_tree(self.history_manager.root, 0, current)

    def _add_node_to_tree(self, node: HistoryNode, depth: int, current: HistoryNode):
        """Recursively add nodes to tree."""
        # Create node widget
        is_current = node == current
        is_selected = self._selected_node and node.node_id == self._selected_node.node_id
        node_widget = self._create_node_widget(node, depth, is_current, is_selected)
        self.tree_layout.insertWidget(self.tree_layout.count() - 1, node_widget)
        self._node_widgets[node.node_id] = node_widget

        # Add children
        for child in node.children:
            self._add_node_to_tree(child, depth + 1, current)

    def _create_node_widget(self, node: HistoryNode, depth: int, is_current: bool, is_selected: bool) -> QWidget:
        """Create a widget for a tree node."""
        widget = QWidget()
        widget.node = node  # Store node reference
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(depth * 30, 5, 10, 5)

        # Indentation indicator
        if depth > 0:
            indent = QLabel("└─")
            indent.setStyleSheet("color: #666666;")
            layout.addWidget(indent)

        # Determine colors based on state
        if is_selected:
            bg_color = "#5a7d9d"  # Selected color
            text_color = "#ffffff"
            font_weight = "bold"
        elif is_current:
            bg_color = "#4a90d9"  # Current node color
            text_color = "#ffffff"
            font_weight = "bold"
        else:
            bg_color = "#2d2d2d"
            text_color = "#cccccc"
            font_weight = "normal"

        # Info
        info = QLabel(f"{_(node.operation_name)} • {node.timestamp}")
        info.setStyleSheet(f"""
            QLabel {{
                color: {text_color};
                font-weight: {font_weight};
                font-size: 12px;
                padding: 8px;
                background-color: {bg_color};
                border-radius: 4px;
                border: {'2px solid #7aaddd' if is_selected else '1px solid #505050'};
            }}
        """)
        layout.addWidget(info)
        layout.addStretch()

        # Make clickable
        widget.setCursor(Qt.CursorShape.PointingHandCursor)
        widget.mousePressEvent = lambda e, n=node: self._on_node_clicked(n)

        return widget

    def _on_node_clicked(self, node: HistoryNode):
        """Handle node click - just select, don't switch."""
        self._selected_node = node
        self.node_selected.emit(node)
        self.refresh()  # Refresh to show selection highlight

    def get_selected_node(self) -> HistoryNode:
        """Get the currently selected node."""
        return self._selected_node

    def clear_selection(self):
        """Clear the current selection."""
        self._selected_node = None
        self.refresh()
