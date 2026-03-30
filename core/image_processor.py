"""
Image processing operations using OpenCV.

This module re-exports all operations from the operations package
for backward compatibility.
"""
# Re-export all operations for backward compatibility
from core.operations import (
    ColorOperations,
    Filters,
    EdgeDetection,
    Morphology,
    Adjustments,
    AdvancedOperations,
    FilterType,
    EdgeType,
    MorphType,
    ColorSpace,
    BinarizeMethod,
    OCREngine,
    get_image_info,
    # OCR functions (now separate from class)
    denoise_for_ocr,
    binarize_for_ocr,
    detect_text_regions,
    crop_text_regions,
    deskew_text,
    recognize_text,
    detect_characters_by_projection,
    detect_table_lines,
)


class ImageProcessor:
    """Provides various image processing operations using OpenCV.

    This class is maintained for backward compatibility.
    All methods delegate to specialized operation classes.
    """

    # Re-export enums for backward compatibility
    FilterType = FilterType
    EdgeType = EdgeType
    MorphType = MorphType
    ColorSpace = ColorSpace
    BinarizeMethod = BinarizeMethod
    OCREngine = OCREngine

    # Color operations
    convert_color_space = ColorOperations.convert_color_space
    invert_image = ColorOperations.invert_image
    apply_sepia = ColorOperations.apply_sepia

    # Filters
    apply_filter = Filters.apply_filter
    apply_cartoon_effect = Filters.apply_cartoon_effect
    apply_sharpen = Filters.apply_sharpen
    apply_emboss = Filters.apply_emboss
    apply_histogram_equalization = Filters.apply_histogram_equalization

    # Edge detection
    detect_edges = EdgeDetection.detect_edges

    # Morphology
    apply_morphology = Morphology.apply_morphology

    # Adjustments
    adjust_brightness_contrast = Adjustments.adjust_brightness_contrast
    apply_threshold = Adjustments.apply_threshold
    rotate_image = Adjustments.rotate_image
    flip_image = Adjustments.flip_image
    resize_image = Adjustments.resize_image
    add_noise = Adjustments.add_noise

    # Advanced
    blur_background = AdvancedOperations.blur_background

    # OCR - now direct function references
    denoise_for_ocr = staticmethod(denoise_for_ocr)
    binarize_for_ocr = staticmethod(binarize_for_ocr)
    detect_text_regions = staticmethod(detect_text_regions)
    crop_text_regions = staticmethod(crop_text_regions)
    detect_characters_by_projection = staticmethod(detect_characters_by_projection)
    detect_table_lines = staticmethod(detect_table_lines)
    deskew_text = staticmethod(deskew_text)
    recognize_text = staticmethod(recognize_text)

    # Utility
    get_image_info = staticmethod(get_image_info)
