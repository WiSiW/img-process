"""
Image processing operations organized by category.
"""
from .color_operations import ColorOperations
from .filters import Filters
from .edge_detection import EdgeDetection
from .morphology import Morphology
from .adjustments import Adjustments
from .advanced import AdvancedOperations
from .base import FilterType, EdgeType, MorphType, ColorSpace, BinarizeMethod, OCREngine, get_image_info

# OCR operations from ocr subpackage
from .ocr.preprocessing import denoise_for_ocr, binarize_for_ocr, deskew_text
from .ocr.detection import detect_text_regions, crop_text_regions, detect_characters_by_projection, detect_table_lines
from .ocr.recognition import recognize_text

__all__ = [
    'ColorOperations',
    'Filters',
    'EdgeDetection',
    'Morphology',
    'Adjustments',
    'AdvancedOperations',
    # OCR preprocessing
    'denoise_for_ocr',
    'binarize_for_ocr',
    'deskew_text',
    # OCR detection
    'detect_text_regions',
    'crop_text_regions',
    # OCR recognition
    'recognize_text',
    # Enums and utilities
    'FilterType',
    'EdgeType',
    'MorphType',
    'ColorSpace',
    'BinarizeMethod',
    'OCREngine',
    'get_image_info',
]
