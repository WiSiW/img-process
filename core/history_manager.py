"""
History manager for tracking image processing operations.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Callable
import cv2
import numpy as np
import copy

from translations.i18n import _, t


@dataclass
class HistoryNode:
    """Represents a single step in the image processing history."""
    image: np.ndarray
    operation_name: str
    description: str
    timestamp: str = field(default_factory=lambda: __import__('datetime').datetime.now().strftime("%H:%M:%S"))
    parent: Optional['HistoryNode'] = None
    children: List['HistoryNode'] = field(default_factory=list)
    node_id: int = field(default_factory=lambda: id(__import__('random').random()))

    def add_child(self, child: 'HistoryNode'):
        """Add a child node to this history node."""
        self.children.append(child)
        child.parent = self

    def __eq__(self, other):
        """Compare nodes by node_id."""
        if not isinstance(other, HistoryNode):
            return False
        return self.node_id == other.node_id

    def __hash__(self):
        """Hash based on node_id."""
        return hash(self.node_id)


class HistoryManager:
    """Manages the history of image processing operations."""

    def __init__(self):
        self.root: Optional[HistoryNode] = None
        self.current: Optional[HistoryNode] = None
        self._observers: List[Callable] = []
        self._node_counter = 0

    def register_observer(self, callback: Callable):
        """Register a callback to be called when history changes."""
        self._observers.append(callback)

    def unregister_observer(self, callback: Callable):
        """Unregister a callback."""
        if callback in self._observers:
            self._observers.remove(callback)

    def _notify_observers(self):
        """Notify all observers that history has changed."""
        for observer in self._observers:
            observer()

    def initialize(self, image: np.ndarray, description: str = ""):
        """Initialize history with the original image."""
        self._node_counter = 0
        self.root = HistoryNode(
            image=copy.deepcopy(image),
            operation_name=_("Load"),
            description=description or _("Original Image"),
            node_id=self._node_counter
        )
        self.current = self.root
        self._notify_observers()

    def add_operation(self, image: np.ndarray, operation_name: str, description: str = "") -> HistoryNode:
        """Add a new operation to the history, creating a new branch if needed."""
        if self.current is None:
            raise ValueError("History not initialized. Call initialize() first.")

        self._node_counter += 1
        new_node = HistoryNode(
            image=copy.deepcopy(image),
            operation_name=operation_name,
            description=description or operation_name,
            node_id=self._node_counter
        )
        self.current.add_child(new_node)
        self.current = new_node
        self._notify_observers()
        return new_node

    def can_undo(self) -> bool:
        """Check if undo is possible."""
        return self.current is not None and self.current.parent is not None

    def can_redo(self) -> bool:
        """Check if redo is possible."""
        return self.current is not None and len(self.current.children) > 0

    def undo(self) -> Optional[np.ndarray]:
        """Undo the last operation."""
        if self.can_undo():
            self.current = self.current.parent
            self._notify_observers()
            return copy.deepcopy(self.current.image)
        return None

    def redo(self) -> Optional[np.ndarray]:
        """Redo the last undone operation."""
        if self.can_redo():
            # For simplicity, redo the last child
            self.current = self.current.children[-1]
            self._notify_observers()
            return copy.deepcopy(self.current.image)
        return None

    def get_current_image(self) -> Optional[np.ndarray]:
        """Get the current image."""
        if self.current:
            return copy.deepcopy(self.current.image)
        return None

    def get_history_path(self) -> List[HistoryNode]:
        """Get the path from root to current node."""
        path = []
        node = self.current
        while node:
            path.append(node)
            node = node.parent
        return list(reversed(path))

    def get_all_branches(self) -> List[HistoryNode]:
        """Get all history nodes in the tree."""
        if not self.root:
            return []

        result = []
        def traverse(node: HistoryNode):
            result.append(node)
            for child in node.children:
                traverse(child)
        traverse(self.root)
        return result

    def jump_to_node(self, node: HistoryNode) -> Optional[np.ndarray]:
        """Jump to a specific history node."""
        self.current = node
        self._notify_observers()
        return copy.deepcopy(self.current.image) if self.current else None

    def clear(self):
        """Clear all history."""
        self.root = None
        self.current = None
        self._node_counter = 0
        self._notify_observers()
