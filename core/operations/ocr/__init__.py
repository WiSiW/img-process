"""
OCR (Optical Character Recognition) operations.

This package provides OCR-related image processing operations organized into:
- preprocessing: Image preprocessing for OCR (denoise, binarize, deskew)
- detection: Text region detection using projection methods
- recognition: Text recognition using various OCR engines
"""
from .preprocessing import denoise_for_ocr, binarize_for_ocr, deskew_text
from .detection import detect_text_regions, crop_text_regions
from .recognition import recognize_text

__all__ = [
    'denoise_for_ocr',
    'binarize_for_ocr',
    'deskew_text',
    'detect_text_regions',
    'crop_text_regions',
    'recognize_text',
]
