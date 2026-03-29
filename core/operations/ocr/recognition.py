"""
Text recognition using various OCR engines.
Supports EasyOCR, Tesseract, and PaddleOCR.
"""
from typing import Tuple
import cv2
import numpy as np

from .base import ensure_bgr, OCREngine


def recognize_text(image: np.ndarray, engine: str = "easyocr",
                   lang: str = "ch_sim+en") -> Tuple[str, np.ndarray, str]:
    """Recognize text in image using specified OCR engine.

    Args:
        image: Input image
        engine: OCR engine - 'easyocr', 'tesseract', or 'paddle'
        lang: Language code

    Returns:
        (recognized_text, result_image_with_boxes, description)
    """
    result_image = image.copy()
    recognized_text = ""

    try:
        if engine == "easyocr":
            recognized_text, result_image = _ocr_easyocr(
                image, lang, result_image)
        elif engine == "tesseract":
            recognized_text, result_image = _ocr_tesseract(
                image, lang, result_image)
        elif engine == "paddle":
            recognized_text, result_image = _ocr_paddle(
                image, lang, result_image)
        else:
            recognized_text = f"Unknown OCR engine: {engine}"

        desc = f"OCR ({engine}): {len(recognized_text)} chars"
    except Exception as e:
        recognized_text = f"OCR Error: {str(e)}"
        desc = f"OCR failed: {str(e)}"

    return recognized_text, result_image, desc


def _ocr_easyocr(image: np.ndarray, lang: str, result_image: np.ndarray) -> Tuple[str, np.ndarray]:
    """Perform OCR using EasyOCR."""
    try:
        import easyocr

        # Initialize reader
        reader = easyocr.Reader([lang.replace("ch_sim", "ch_sim").replace("en", "en")])

        # Perform OCR
        results = reader.readtext(image)

        # Extract text and draw boxes
        texts = []
        for (bbox, text, prob) in results:
            texts.append(text)
            # Draw bounding box
            pts = np.array(bbox, np.int32).reshape((-1, 1, 2))
            cv2.polylines(result_image, [pts], True, (0, 255, 0), 2)
            # Draw text
            cv2.putText(result_image, text[:20], (int(bbox[0][0]), int(bbox[0][1]) - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        return "\n".join(texts), result_image
    except ImportError:
        return "EasyOCR not installed. Install with: pip install easyocr", result_image


def _ocr_tesseract(image: np.ndarray, lang: str, result_image: np.ndarray) -> Tuple[str, np.ndarray]:
    """Perform OCR using Tesseract."""
    try:
        import pytesseract
        from PIL import Image

        # Convert to PIL Image
        if len(image.shape) == 3:
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = Image.fromarray(image)

        # Configure language
        lang_code = "chi_sim+eng" if "ch" in lang else "eng"

        # Get detailed data with boxes
        data = pytesseract.image_to_data(pil_image, lang=lang_code, output_type=pytesseract.Output.DICT)

        texts = []
        n_boxes = len(data['text'])
        for i in range(n_boxes):
            if int(data['conf'][i]) > 30:  # Confidence threshold
                text = data['text'][i].strip()
                if text:
                    x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                    texts.append(text)
                    cv2.rectangle(result_image, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Get full text
        full_text = pytesseract.image_to_string(pil_image, lang=lang_code)

        return full_text.strip(), result_image
    except ImportError:
        return "Tesseract not installed. Install with: pip install pytesseract", result_image


def _ocr_paddle(image: np.ndarray, lang: str, result_image: np.ndarray) -> Tuple[str, np.ndarray]:
    """Perform OCR using PaddleOCR."""
    try:
        from paddleocr import PaddleOCR

        # Initialize OCR
        ocr = PaddleOCR(use_angle_cls=True, lang="ch" if "ch" in lang else "en")

        # Perform OCR
        result = ocr.ocr(image, cls=True)

        texts = []
        if result[0] is not None:
            for line in result[0]:
                if line:
                    bbox = line[0]
                    text = line[1][0]
                    conf = line[1][1]
                    texts.append(text)

                    # Draw box
                    pts = np.array(bbox, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(result_image, [pts], True, (0, 255, 0), 2)

        return "\n".join(texts), result_image
    except ImportError:
        return "PaddleOCR not installed. Install with: pip install paddleocr", result_image
