"""
Data models for table recognition.
"""
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import numpy as np


@dataclass
class TableLine:
    """Represents a detected table line."""
    start: int
    end: int
    is_outer: bool = False
    label: str = ""

    @property
    def center(self) -> int:
        """Get the center position of the line."""
        return (self.start + self.end) // 2

    @property
    def thickness(self) -> int:
        """Get the thickness of the line."""
        return self.end - self.start


@dataclass
class ProjectionData:
    """Stores projection data for a row or region."""
    projection: np.ndarray
    max_val: float
    peak_threshold_pct: float

    def is_above_threshold(self, value: float) -> bool:
        """Check if value is above the peak threshold."""
        if self.max_val <= 0:
            return False
        pct = (value / self.max_val) * 100
        return pct >= self.peak_threshold_pct


@dataclass
class TableRecognitionResult:
    """Result of table recognition operation."""

    # Detected lines
    vertical_lines: List[Tuple[int, int]] = field(default_factory=list)
    horizontal_lines: List[Tuple[int, int]] = field(default_factory=list)

    # Outer border flags
    vertical_outer_flags: List[bool] = field(default_factory=list)
    horizontal_outer_flags: List[bool] = field(default_factory=list)

    # Visualization
    result_image: Optional[np.ndarray] = None
    combined_visualization: Optional[np.ndarray] = None

    # Projection data
    h_projection: Optional[np.ndarray] = None
    h_proj_max: float = 1.0
    v_proj_data: List[dict] = field(default_factory=list)

    # Table boundaries
    table_top: int = 0
    table_bottom: int = 0
    table_left: int = 0
    table_right: int = 0

    # Parameters used
    v_peak_pct: float = 80.0
    h_peak_pct: float = 80.0

    # Image dimensions
    image_height: int = 0
    image_width: int = 0

    # Section widths for visualization layout
    section_widths: Tuple[int, int, int, int] = (0, 0, 0, 0)  # image, h_proj, rows, v_proj
    v_vis_width: int = 0

    def get_line_info(self) -> str:
        """Get formatted line information for display."""
        lines = []
        lines.append(f"Vertical lines: {len(self.vertical_lines)}")
        for idx, (start, end) in enumerate(self.vertical_lines):
            line_type = "Outer" if idx == 0 or idx == len(self.vertical_lines) - 1 else "Inner"
            lines.append(f"  [V{idx+1}] x={(start+end)//2} - {line_type}")

        lines.append(f"Horizontal lines: {len(self.horizontal_lines)}")
        for idx, (start, end) in enumerate(self.horizontal_lines):
            is_outer = self.horizontal_outer_flags[idx] if idx < len(self.horizontal_outer_flags) else False
            line_type = "Outer" if is_outer else "Inner"
            lines.append(f"  [H{idx+1}] y={(start+end)//2} - {line_type}")

        return "\n".join(lines)

    def get_section_at(self, x: int) -> str:
        """Determine which visualization section the x coordinate falls into."""
        w, h_vis_width, rows_width, v_vis_width = self.section_widths

        if x < w:
            return "image"
        elif x < w + h_vis_width:
            return "h_proj"
        elif x < w + h_vis_width + rows_width:
            return "rows"
        elif x < w + h_vis_width + rows_width + v_vis_width:
            return "v_proj"
        else:
            return "unknown"

    def get_section_coordinates(self, x: int, y: int) -> Tuple[str, int, int]:
        """Get section name and local coordinates for a point."""
        w, h_vis_width, rows_width, v_vis_width = self.section_widths

        if x < w:
            return "image", x, y
        elif x < w + h_vis_width:
            return "h_proj", x - w, y
        elif x < w + h_vis_width + rows_width:
            return "rows", x - w - h_vis_width, y
        elif x < w + h_vis_width + rows_width + v_vis_width:
            return "v_proj", x - w - h_vis_width - rows_width, y
        else:
            return "unknown", x, y
