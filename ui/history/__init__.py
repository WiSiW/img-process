"""
History viewing module for image processing application.

This module provides functionality for:
- Viewing processing history in tree/flow layout
- Displaying image thumbnails with operation info
- Viewing detailed image statistics and info
- Navigating through history nodes
- Exporting operation history
"""

from .models import HistoryViewConfig
from .thumbnail_widget import HistoryThumbnailWidget
from .detail_dialog import ImageDetailDialog
from .tree_widget import HistoryTreeWidget
from .viewer_dialog import HistoryViewerDialog, HistoryTreeDialog

__all__ = [
    'HistoryViewConfig',
    'HistoryThumbnailWidget',
    'ImageDetailDialog',
    'HistoryTreeWidget',
    'HistoryViewerDialog',
    'HistoryTreeDialog',
]
