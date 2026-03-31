"""
Character recognition module for OCR operations.
Handles line detection, character detection, and text recognition.
"""
import numpy as np
import cv2
from typing import List, Tuple, Optional
from dataclasses import dataclass

from translations.i18n import _
from core.image_processor import ImageProcessor
from core.operations.ocr.detection import vertical_projection, horizontal_projection

from PyQt6.QtWidgets import (
    QWidget, QDialog,
)
from PyQt6.QtCore import Qt

@dataclass
class LineRegion:
    """Represents a detected text line."""
    idx: int
    x: int
    y: int
    width: int
    height: int


@dataclass
class CharacterRegion:
    """Represents a detected character."""
    idx: int
    x: int
    y: int
    width: int
    height: int
    line_idx: int


class CharacterRecognitionProcessor:
    """Processor for character-by-character OCR using projection-based detection."""

    def __init__(self):
        self.lines: List[LineRegion] = []
        self.characters: List[CharacterRegion] = []
        self._binary_image: Optional[np.ndarray] = None
        self._original_image: Optional[np.ndarray] = None

    def process_image(self, image: np.ndarray) -> bool:
        """Initialize processing with an image."""
        self._original_image = image.copy()

        # Convert to grayscale and binarize
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        self._binary_image = binary

        return True

    def detect_lines(self, min_line_height: int = 10,
                    line_threshold: float = 0.05) -> List[LineRegion]:
        """Detect text lines using horizontal projection."""
        self.lines = []

        if self._binary_image is None:
            return self.lines

        # Calculate horizontal projection (row sums)
        h_proj = np.sum(self._binary_image, axis=1)

        # Smooth projection
        window_size = 3
        if len(h_proj) >= window_size:
            kernel = np.ones(window_size) / window_size
            smoothed = np.convolve(h_proj, kernel, mode='same')
        else:
            smoothed = h_proj

        max_proj = np.max(smoothed)
        if max_proj == 0:
            return self.lines

        threshold = max_proj * line_threshold
        img_width = self._binary_image.shape[1]

        in_line = False
        line_start = 0

        for i, val in enumerate(smoothed):
            if val > threshold and not in_line:
                in_line = True
                line_start = i
            elif val <= threshold and in_line:
                in_line = False
                if i - line_start >= min_line_height:
                    line = LineRegion(
                        idx=len(self.lines),
                        x=0,
                        y=line_start,
                        width=img_width,
                        height=i - line_start
                    )
                    self.lines.append(line)

        if in_line and len(smoothed) - line_start >= min_line_height:
            line = LineRegion(
                idx=len(self.lines),
                x=0,
                y=line_start,
                width=img_width,
                height=len(smoothed) - line_start
            )
            self.lines.append(line)

        return self.lines

    def detect_characters_in_line(self, line_idx: int,
                                   min_char_width: int = 5,
                                   char_threshold: float = 0.05,
                                   char_gap: int = 3) -> List[CharacterRegion]:
        """Detect characters in a specific line using vertical projection."""
        self.characters = []

        if line_idx < 0 or line_idx >= len(self.lines):
            return self.characters

        if self._binary_image is None:
            return self.characters

        line = self.lines[line_idx]
        line_binary = self._binary_image[line.y:line.y+line.height, :]

        # Calculate vertical projection (column sums)
        v_proj = np.sum(line_binary, axis=0)

        # Smooth projection
        window_size = 3
        if len(v_proj) >= window_size:
            kernel = np.ones(window_size) / window_size
            smoothed = np.convolve(v_proj, kernel, mode='same')
        else:
            smoothed = v_proj

        max_proj = np.max(smoothed)
        if max_proj == 0:
            return self.characters

        threshold = max_proj * char_threshold

        in_char = False
        char_start = 0
        char_boxes = []

        for i, val in enumerate(smoothed):
            if val > threshold and not in_char:
                in_char = True
                char_start = i
            elif val <= threshold and in_char:
                in_char = False
                if i - char_start >= min_char_width:
                    char_boxes.append((char_start, line.y, i - char_start, line.height))

        if in_char and len(smoothed) - char_start >= min_char_width:
            char_boxes.append((char_start, line.y, len(smoothed) - char_start, line.height))

        # Merge nearby characters
        if len(char_boxes) > 1:
            merged = [char_boxes[0]]
            for current in char_boxes[1:]:
                last = merged[-1]
                if current[0] - (last[0] + last[2]) <= char_gap:
                    merged[-1] = (last[0], last[1], current[0] + current[2] - last[0], last[3])
                else:
                    merged.append(current)
            char_boxes = merged

        # Create CharacterRegion objects
        for idx, (x, y, w, h) in enumerate(char_boxes):
            char = CharacterRegion(
                idx=idx,
                x=x,
                y=y,
                width=w,
                height=h,
                line_idx=line_idx
            )
            self.characters.append(char)

        return self.characters

    def recognize_character(self, char_idx: int,
                           engine: str = "easyocr",
                           language: str = "ch_sim+en") -> str:
        """Recognize a single character."""
        if char_idx < 0 or char_idx >= len(self.characters):
            return ""

        char = self.characters[char_idx]
        char_image = self._original_image[char.y:char.y+char.height,
                                          char.x:char.x+char.width]

        try:
            result = ImageProcessor.recognize_text(char_image, engine, language)
            return result[0].strip() if result else ""
        except Exception as e:
            return f"(error: {str(e)})"

    def recognize_all_characters(self,
                                engine: str = "easyocr",
                                language: str = "ch_sim+en") -> List[Tuple[int, str]]:
        """Recognize all detected characters."""
        results = []
        for idx in range(len(self.characters)):
            text = self.recognize_character(idx, engine, language)
            results.append((idx, text))
        return results

    def get_horizontal_projection(self) -> np.ndarray:
        """Get horizontal projection for line detection."""
        if self._binary_image is None:
            return np.array([])
        return np.sum(self._binary_image, axis=1)

    def get_vertical_projection_for_line(self, line_idx: int) -> np.ndarray:
        """Get vertical projection for a specific line."""
        if line_idx < 0 or line_idx >= len(self.lines) or self._binary_image is None:
            return np.array([])

        line = self.lines[line_idx]
        line_binary = self._binary_image[line.y:line.y+line.height, :]
        return np.sum(line_binary, axis=0)

    def get_image(self) -> Optional[np.ndarray]:
        """Get the original image."""
        return self._original_image.copy() if self._original_image is not None else None

    def get_binary_image(self) -> Optional[np.ndarray]:
        """Get the binary image."""
        return self._binary_image.copy() if self._binary_image is not None else None

    def clear_characters(self):
        """Clear detected characters."""
        self.characters = []

    def clear(self):
        """Clear all data."""
        self.lines = []
        self.characters = []
        self._binary_image = None
        self._original_image = None


class CharacterRecognitionDialog(QDialog):
    """Dialog for detecting and recognizing individual characters."""

    def __init__(self, image: np.ndarray, parent=None):
        from PyQt6.QtWidgets import (
            QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
            QScrollArea, QTextEdit, QGroupBox, QSpinBox,
            QDoubleSpinBox, QGridLayout, QSlider, QSplitter
        )
        from PyQt6.QtCore import Qt

        super().__init__(parent)
        self.setWindowTitle(_("Character Recognition"))
        self.setMinimumSize(1200, 900)

        self._processor = CharacterRecognitionProcessor()
        self._processor.process_image(image)

        self._current_line_idx = -1

        self._setup_ui()
        self._detect_lines()

    def _setup_ui(self):
        """Setup the UI components."""
        from PyQt6.QtWidgets import (
            QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
            QScrollArea, QTextEdit, QGroupBox, QSpinBox,
            QDoubleSpinBox, QGridLayout, QSlider, QSplitter
        )
        from PyQt6.QtCore import Qt

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # Top info label
        self.info_label = QLabel(_("Step 1: Select a line to detect characters"))
        self.info_label.setStyleSheet("""
            QLabel {
                background-color: #4a90d9;
                color: white;
                padding: 10px;
                font-weight: bold;
                font-size: 14px;
                border-radius: 4px;
            }
        """)
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)

        # Main splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)

        # Left panel - Main image display
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # Zoom controls
        zoom_widget = QWidget()
        zoom_layout = QHBoxLayout(zoom_widget)
        zoom_layout.setContentsMargins(0, 5, 0, 5)

        self.btn_zoom_out = QPushButton("-")
        self.btn_zoom_out.setFixedSize(30, 30)
        self.btn_zoom_out.clicked.connect(lambda: self._zoom_by_factor(0.8))
        zoom_layout.addWidget(self.btn_zoom_out)

        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(10, 500)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        zoom_layout.addWidget(self.zoom_slider, 1)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedSize(30, 30)
        self.btn_zoom_in.clicked.connect(lambda: self._zoom_by_factor(1.25))
        zoom_layout.addWidget(self.btn_zoom_in)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setFixedWidth(60)
        zoom_layout.addWidget(self.zoom_label)

        left_layout.addWidget(zoom_widget)

        # Main scroll area
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setWidget(self.image_label)

        left_layout.addWidget(self.scroll_area)
        splitter.addWidget(left_widget)

        # Right panel
        right_widget = QWidget()
        right_widget.setMaximumWidth(450)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(10)

        # Detection parameters
        params_group = QGroupBox(_("Detection Parameters"))
        params_layout = QGridLayout(params_group)

        params_layout.addWidget(QLabel(_("Min Line Height:")), 0, 0)
        self.min_line_height = QSpinBox()
        self.min_line_height.setRange(5, 100)
        self.min_line_height.setValue(10)
        params_layout.addWidget(self.min_line_height, 0, 1)

        params_layout.addWidget(QLabel(_("Min Char Width:")), 1, 0)
        self.min_char_width = QSpinBox()
        self.min_char_width.setRange(3, 50)
        self.min_char_width.setValue(5)
        params_layout.addWidget(self.min_char_width, 1, 1)

        params_layout.addWidget(QLabel(_("Line Threshold:")), 2, 0)
        self.line_threshold = QDoubleSpinBox()
        self.line_threshold.setRange(0.01, 0.5)
        self.line_threshold.setSingleStep(0.01)
        self.line_threshold.setValue(0.05)
        params_layout.addWidget(self.line_threshold, 2, 1)

        params_layout.addWidget(QLabel(_("Char Threshold:")), 3, 0)
        self.char_threshold = QDoubleSpinBox()
        self.char_threshold.setRange(0.01, 0.5)
        self.char_threshold.setSingleStep(0.01)
        self.char_threshold.setValue(0.05)
        params_layout.addWidget(self.char_threshold, 3, 1)

        params_layout.addWidget(QLabel(_("Char Gap:")), 4, 0)
        self.char_gap = QSpinBox()
        self.char_gap.setRange(1, 20)
        self.char_gap.setValue(3)
        params_layout.addWidget(self.char_gap, 4, 1)

        right_layout.addWidget(params_group)

        # Buttons
        btn_layout = QHBoxLayout()
        self.btn_detect_lines = QPushButton(_("Detect Lines"))
        self.btn_detect_lines.clicked.connect(self._detect_lines)
        btn_layout.addWidget(self.btn_detect_lines)

        self.btn_detect_chars = QPushButton(_("Detect Characters"))
        self.btn_detect_chars.clicked.connect(self._detect_characters)
        self.btn_detect_chars.setEnabled(False)
        btn_layout.addWidget(self.btn_detect_chars)

        right_layout.addLayout(btn_layout)

        # Results
        results_group = QGroupBox(_("Recognition Results"))
        results_layout = QVBoxLayout(results_group)

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumHeight(200)
        results_layout.addWidget(self.result_text)

        self.btn_recognize_all = QPushButton(_("Recognize All"))
        self.btn_recognize_all.clicked.connect(self._recognize_all)
        self.btn_recognize_all.setEnabled(False)
        results_layout.addWidget(self.btn_recognize_all)

        right_layout.addWidget(results_group)

        # Close button
        self.btn_close = QPushButton(_("Close"))
        self.btn_close.clicked.connect(self.accept)
        right_layout.addWidget(self.btn_close)

        right_layout.addStretch()

        splitter.addWidget(right_widget)

    def _detect_lines(self):
        """Detect text lines."""
        lines = self._processor.detect_lines(
            min_line_height=self.min_line_height.value(),
            line_threshold=self.line_threshold.value()
        )

        self._update_display()
        self.info_label.setText(_("Lines detected: {count}").format(count=len(lines)))
        self.btn_detect_chars.setEnabled(len(lines) > 0)

    def _detect_characters(self):
        """Detect characters in current line."""
        if self._current_line_idx < 0:
            return

        chars = self._processor.detect_characters_in_line(
            self._current_line_idx,
            min_char_width=self.min_char_width.value(),
            char_threshold=self.char_threshold.value(),
            char_gap=self.char_gap.value()
        )

        self._update_display()
        self.info_label.setText(
            _("Characters detected: {count}").format(count=len(chars))
        )
        self.btn_recognize_all.setEnabled(len(chars) > 0)

    def _recognize_all(self):
        """Recognize all characters."""
        results = self._processor.recognize_all_characters()

        self.result_text.clear()
        all_texts = []
        for idx, text in results:
            self.result_text.append(f"[{idx + 1}]: {text}")
            if text and not text.startswith("(error"):
                all_texts.append(text)

        self.result_text.append("\n" + _("Combined: ") + "".join(all_texts))

    def _zoom_by_factor(self, factor: float):
        """Zoom by a factor."""
        value = int(self.zoom_slider.value() * factor)
        self.zoom_slider.setValue(max(10, min(500, value)))

    def _on_zoom_changed(self, value: int):
        """Handle zoom change."""
        self.zoom_label.setText(f"{value}%")
        self._update_display()

    def _update_display(self):
        """Update the image display."""
        from PyQt6.QtGui import QImage, QPixmap
        from PyQt6.QtCore import QSize

        image = self._processor.get_image()
        if image is None:
            return

        # Draw detected regions
        display = image.copy()

        # Draw lines
        for line in self._processor.lines:
            color = (0, 0, 255) if line.idx == self._current_line_idx else (0, 255, 0)
            cv2.rectangle(display, (line.x, line.y),
                         (line.x + line.width, line.y + line.height), color, 2)

        # Draw characters
        for char in self._processor.characters:
            cv2.rectangle(display, (char.x, char.y),
                         (char.x + char.width, char.y + char.height), (0, 255, 0), 2)

        # Convert to QPixmap
        height, width = display.shape[:2]
        rgb_image = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

        q_image = QImage(rgb_image.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        # Scale
        zoom = self.zoom_slider.value() / 100.0
        scaled = pixmap.scaled(
            int(width * zoom), int(height * zoom),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.image_label.setPixmap(scaled)
        self.image_label.setFixedSize(scaled.size())
