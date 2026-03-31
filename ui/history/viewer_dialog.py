"""
History viewer dialog - main dialog for viewing processing history.
"""
from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton
from PyQt6.QtCore import Qt, pyqtSignal

from core.history_manager import HistoryNode, HistoryManager
from translations.i18n import _
from ui.history_flow_widget import BranchTreeWidget
from .tree_widget import HistoryTreeWidget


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

        # Flow view with branches
        self.branch_widget = BranchTreeWidget(self.history_manager)
        self.branch_widget.node_selected.connect(self._on_node_selected)
        layout.addWidget(self.branch_widget)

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
        self.branch_widget.refresh()

    def _on_node_selected(self, node: HistoryNode):
        """Handle node selection from flow view - switch to selected image."""
        # Jump to the selected node and make it current
        self.history_manager.jump_to_node(node)
        # Close the dialog
        self.accept()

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
        tree_widget.node_selected.connect(lambda node: self._switch_to_node(node, tree_dialog))
        layout.addWidget(tree_widget)

        tree_dialog.exec()

    def _switch_to_node(self, node: HistoryNode, dialog_to_close: QDialog = None):
        """Switch to the selected node and close dialogs."""
        self.history_manager.jump_to_node(node)
        # Close the provided dialog first if any
        if dialog_to_close:
            dialog_to_close.accept()
        # Then close the main history dialog
        self.accept()
