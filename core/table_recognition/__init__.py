"""
Table recognition module for detecting and visualizing table structures.

This module provides functionality for:
- Detecting table grid lines using projection-based methods
- Visualizing table structures with projections
- Identifying table cells and regions
"""

from .models import TableRecognitionResult, TableLine, ProjectionData
from .detector import TableDetector, detect_table_lines
from .visualizer import TableVisualizer, create_projection_visualization

__all__ = [
    # Models
    'TableRecognitionResult',
    'TableLine',
    'ProjectionData',
    # Detector
    'TableDetector',
    'detect_table_lines',
    # Visualizer
    'TableVisualizer',
    'create_projection_visualization',
]
