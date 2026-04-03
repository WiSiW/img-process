"""
Dialogs for viewing image processing history.

This module is kept for backward compatibility.
All implementations have been moved to ui.history subpackage.
"""

# Re-export from new history module for backward compatibility
from ui.history import (
    HistoryThumbnailWidget,
    ImageDetailDialog,
    HistoryTreeWidget,
    HistoryViewerDialog,
    HistoryTreeDialog,
)

__all__ = [
    'HistoryThumbnailWidget',
    'ImageDetailDialog',
    'HistoryTreeWidget',
    'HistoryViewerDialog',
    'HistoryTreeDialog',
]
