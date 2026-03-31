"""
Data models and configuration for history viewing.
"""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class HistoryViewConfig:
    """Configuration for history viewer display."""

    # Thumbnail sizes
    thumbnail_width: int = 160
    thumbnail_height: int = 120
    thumbnail_fixed_size: Tuple[int, int] = (180, 220)

    # Dialog sizes
    dialog_min_width: int = 900
    dialog_min_height: int = 500
    detail_dialog_min_width: int = 800
    detail_dialog_min_height: int = 600
    tree_dialog_min_width: int = 600
    tree_dialog_min_height: int = 400

    # Image display limits
    max_display_width: int = 600
    max_display_height: int = 450

    # Style colors
    bg_color: str = "#2d2d2d"
    card_bg_color: str = "#3d3d3d"
    card_hover_color: str = "#4d4d4d"
    accent_color: str = "#4a90d9"
    accent_hover_color: str = "#5aa0e9"
    text_color: str = "#cccccc"
    text_muted: str = "#888888"
    text_dark: str = "#666666"

    @classmethod
    def default(cls) -> 'HistoryViewConfig':
        """Get default configuration."""
        return cls()
