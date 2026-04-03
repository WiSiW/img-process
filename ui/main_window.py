"""
Main window for the image processing application.
"""
import os
from datetime import datetime

import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox,
    QMenuBar, QMenu, QToolBar, QStatusBar, QFrame,
    QSplitter, QScrollArea, QGridLayout, QSizePolicy,
    QDialog, QLineEdit, QSpinBox, QDoubleSpinBox,
    QComboBox, QDialogButtonBox, QGroupBox, QSlider,
    QProgressBar, QApplication, QScrollBar, QColorDialog,
    QWidgetAction
)
from PyQt6.QtGui import QAction, QIcon, QKeySequence, QPixmap, QColor
from PyQt6.QtCore import Qt, QSize, pyqtSignal, QThread

from ui.image_view import ImageViewWidget, ImageInfoWidget
from ui.history import HistoryViewerDialog, ImageDetailDialog
from ui.character_recognition import CharacterRecognitionDialog, CharacterRecognitionProcessor
from ui.table_recognition_dialog import TableRecognitionDialog, TableRecognitionController
from ui.custom_projection_dialog import CustomProjectionDialog, CustomProjectionController
from core.image_processor import ImageProcessor
from core.operations import FilterType, EdgeType, MorphType, ColorSpace
from core.history_manager import HistoryManager
from translations.i18n import _, t, get_available_languages, set_language, get_language

class ParameterDialog(QDialog):
    """Dialog for entering operation parameters."""

    def __init__(self, title_key: str, params: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_(title_key))
        self.params = {}
        self._setup_ui(params)

    def _setup_ui(self, params):
        """Setup parameter inputs."""
        layout = QVBoxLayout(self)

        for param in params:
            name_key = param["name"]
            param_type = param["type"]

            row = QHBoxLayout()
            row.addWidget(QLabel(f"{_(name_key)}:"))

            if param_type == "int":
                widget = QSpinBox()
                widget.setRange(param.get("min", 0), param.get("max", 100))
                widget.setValue(param.get("default", 0))
            elif param_type == "float":
                widget = QDoubleSpinBox()
                widget.setRange(param.get("min", 0.0), param.get("max", 100.0))
                widget.setValue(param.get("default", 1.0))
                widget.setSingleStep(0.1)
            elif param_type == "choice":
                widget = QComboBox()
                # Translate choices if they are translation keys
                choices = param.get("choices", [])
                translated_choices = [_(c) if c in ["Horizontal", "Vertical", "Both", "gaussian", "salt_pepper"] else c for c in choices]
                widget.addItems(translated_choices)
                widget.setCurrentText(_(param.get("default", "")))
            elif param_type == "slider":
                widget = QSlider(Qt.Orientation.Horizontal)
                widget.setRange(param.get("min", 0), param.get("max", 100))
                widget.setValue(param.get("default", 50))

            self.params[name_key] = widget
            row.addWidget(widget)
            layout.addLayout(row)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_values(self) -> dict:
        """Get the parameter values."""
        values = {}
        for name_key, widget in self.params.items():
            if isinstance(widget, QSpinBox):
                values[name_key] = widget.value()
            elif isinstance(widget, QDoubleSpinBox):
                values[name_key] = widget.value()
            elif isinstance(widget, QComboBox):
                values[name_key] = widget.currentText()
            elif isinstance(widget, QSlider):
                values[name_key] = widget.value()
        return values


class ProcessingButton(QPushButton):
    """Custom button for processing operations."""

    def __init__(self, text_key: str, tooltip_key: str = "", parent=None):
        super().__init__(_(text_key), parent)
        self.setToolTip(_(tooltip_key))
        self.setMinimumHeight(36)
        self.setStyleSheet("""
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #5aa0e9;
            }
            QPushButton:pressed {
                background-color: #3a80c9;
            }
            QPushButton:disabled {
                background-color: #3d3d3d;
                color: #888888;
            }
        """)


class LanguageDialog(QDialog):
    """Dialog for selecting language."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Select Language"))
        self.setMinimumWidth(300)
        self._setup_ui()

    def _setup_ui(self):
        """Setup UI."""
        layout = QVBoxLayout(self)

        label = QLabel(_("Language"))
        layout.addWidget(label)

        self.lang_combo = QComboBox()
        self.lang_map = get_available_languages()
        for code, name in self.lang_map.items():
            self.lang_combo.addItem(name, code)

        # Set current language
        current = get_language()
        index = self.lang_combo.findData(current)
        if index >= 0:
            self.lang_combo.setCurrentIndex(index)

        layout.addWidget(self.lang_combo)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_selected_language(self) -> str:
        """Get selected language code."""
        return self.lang_combo.currentData()


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(_("OpenCV Image Processor"))
        self.setMinimumSize(1200, 800)

        self.history_manager = HistoryManager()
        self.current_file_path: str = None
        self._detected_text_regions: list = []  # Store detected text regions for OCR
        self._table_controller = TableRecognitionController()  # Table recognition controller

        self._setup_ui()
        self._create_menus()
        self._create_toolbar()
        self._create_statusbar()
        self._connect_signals()

        # Update UI state
        self._update_ui_state()

    def _setup_ui(self):
        """Setup the main UI."""
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Main splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # Left panel - Image view
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)

        # Image info
        self.image_info = ImageInfoWidget()
        left_layout.addWidget(self.image_info)

        # Image view
        self.image_view = ImageViewWidget()
        left_layout.addWidget(self.image_view, 1)

        splitter.addWidget(left_panel)

        # Right panel - Processing controls
        right_panel = self._create_control_panel()
        splitter.addWidget(right_panel)

        splitter.setSizes([800, 400])

    def _create_control_panel(self) -> QWidget:
        """Create the right control panel."""
        panel = QWidget()
        panel.setMinimumWidth(350)
        panel.setMaximumWidth(450)
        panel.setStyleSheet("""
            QWidget {
                background-color: #f5f5f5;
            }
        """)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)

        # Title
        title = QLabel(f"<b style='color: #333333; font-size: 16px;'>{_('Image Processing')}</b>")
        layout.addWidget(title)

        # Scroll area for buttons
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("""
            QScrollArea {
                background-color: #f5f5f5;
                border: none;
            }
            QScrollBar:vertical {
                background: #e0e0e0;
                width: 12px;
            }
            QScrollBar::handle:vertical {
                background: #b0b0b0;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical:hover {
                background: #909090;
            }
        """)

        button_container = QWidget()
        button_layout = QVBoxLayout(button_container)
        button_layout.setSpacing(10)
        button_layout.setContentsMargins(5, 5, 5, 5)

        # Color Operations
        color_group = QGroupBox(_("Color Operations"))
        color_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #cccccc;
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        color_layout = QGridLayout()

        self.btn_gray = ProcessingButton("Grayscale", "Convert to grayscale")
        self.btn_gray.clicked.connect(lambda: self._apply_color_space(ColorSpace.GRAY))
        color_layout.addWidget(self.btn_gray, 0, 0)

        self.btn_hsv = ProcessingButton("HSV", "Convert to HSV")
        self.btn_hsv.clicked.connect(lambda: self._apply_color_space(ColorSpace.HSV))
        color_layout.addWidget(self.btn_hsv, 0, 1)

        self.btn_lab = ProcessingButton("LAB", "Convert to LAB")
        self.btn_lab.clicked.connect(lambda: self._apply_color_space(ColorSpace.LAB))
        color_layout.addWidget(self.btn_lab, 1, 0)

        self.btn_invert = ProcessingButton("Invert", "Invert colors")
        self.btn_invert.clicked.connect(self._apply_invert)
        color_layout.addWidget(self.btn_invert, 1, 1)

        self.btn_sepia = ProcessingButton("Sepia", "Apply sepia tone effect")
        self.btn_sepia.clicked.connect(self._apply_sepia)
        color_layout.addWidget(self.btn_sepia, 2, 0)

        self.btn_cartoon = ProcessingButton("Cartoon", "Apply cartoon effect")
        self.btn_cartoon.clicked.connect(self._apply_cartoon)
        color_layout.addWidget(self.btn_cartoon, 2, 1)

        color_group.setLayout(color_layout)
        button_layout.addWidget(color_group)

        # Filters
        filter_group = QGroupBox(_("Filters"))
        filter_group.setStyleSheet(color_group.styleSheet())
        filter_layout = QGridLayout()

        self.btn_blur = ProcessingButton("Gaussian Blur", "Apply Gaussian blur")
        self.btn_blur.clicked.connect(self._apply_blur)
        filter_layout.addWidget(self.btn_blur, 0, 0)

        self.btn_median = ProcessingButton("Median", "Apply median filter")
        self.btn_median.clicked.connect(self._apply_median)
        filter_layout.addWidget(self.btn_median, 0, 1)

        self.btn_sharpen = ProcessingButton("Sharpen", "Apply sharpening filter")
        self.btn_sharpen.clicked.connect(self._apply_sharpen)
        filter_layout.addWidget(self.btn_sharpen, 1, 0)

        self.btn_emboss = ProcessingButton("Emboss", "Apply emboss effect")
        self.btn_emboss.clicked.connect(self._apply_emboss)
        filter_layout.addWidget(self.btn_emboss, 1, 1)

        self.btn_bilateral = ProcessingButton("Bilateral", "Apply bilateral filter")
        self.btn_bilateral.clicked.connect(self._apply_bilateral)
        filter_layout.addWidget(self.btn_bilateral, 2, 0)

        self.btn_hist_eq = ProcessingButton("Hist Equalize", "Apply histogram equalization")
        self.btn_hist_eq.clicked.connect(self._apply_hist_eq)
        filter_layout.addWidget(self.btn_hist_eq, 2, 1)

        filter_group.setLayout(filter_layout)
        button_layout.addWidget(filter_group)

        # Edge Detection
        edge_group = QGroupBox(_("Edge Detection"))
        edge_group.setStyleSheet(color_group.styleSheet())
        edge_layout = QGridLayout()

        self.btn_canny = ProcessingButton("Canny", "Apply Canny edge detection")
        self.btn_canny.clicked.connect(self._apply_canny)
        edge_layout.addWidget(self.btn_canny, 0, 0)

        self.btn_sobel = ProcessingButton("Sobel", "Apply Sobel edge detection")
        self.btn_sobel.clicked.connect(self._apply_sobel)
        edge_layout.addWidget(self.btn_sobel, 0, 1)

        self.btn_laplacian = ProcessingButton("Laplacian", "Apply Laplacian edge detection")
        self.btn_laplacian.clicked.connect(self._apply_laplacian)
        edge_layout.addWidget(self.btn_laplacian, 1, 0)

        self.btn_scharr = ProcessingButton("Scharr", "Apply Scharr edge detection")
        self.btn_scharr.clicked.connect(self._apply_scharr)
        edge_layout.addWidget(self.btn_scharr, 1, 1)

        edge_group.setLayout(edge_layout)
        button_layout.addWidget(edge_group)

        # Morphology
        morph_group = QGroupBox(_("Morphological Operations"))
        morph_group.setStyleSheet(color_group.styleSheet())
        morph_layout = QGridLayout()

        self.btn_erode = ProcessingButton("Erosion", "Apply erosion")
        self.btn_erode.clicked.connect(self._apply_erode)
        morph_layout.addWidget(self.btn_erode, 0, 0)

        self.btn_dilate = ProcessingButton("Dilation", "Apply dilation")
        self.btn_dilate.clicked.connect(self._apply_dilate)
        morph_layout.addWidget(self.btn_dilate, 0, 1)

        self.btn_open = ProcessingButton("Opening", "Apply morphological opening")
        self.btn_open.clicked.connect(self._apply_open)
        morph_layout.addWidget(self.btn_open, 1, 0)

        self.btn_close = ProcessingButton("Closing", "Apply morphological closing")
        self.btn_close.clicked.connect(self._apply_close)
        morph_layout.addWidget(self.btn_close, 1, 1)

        morph_group.setLayout(morph_layout)
        button_layout.addWidget(morph_group)

        # Adjustments
        adjust_group = QGroupBox(_("Adjustments"))
        adjust_group.setStyleSheet(color_group.styleSheet())
        adjust_layout = QGridLayout()

        self.btn_brightness = ProcessingButton("Brightness", "Adjust brightness and contrast")
        self.btn_brightness.clicked.connect(self._apply_brightness)
        adjust_layout.addWidget(self.btn_brightness, 0, 0)

        self.btn_threshold = ProcessingButton("Threshold", "Apply threshold")
        self.btn_threshold.clicked.connect(self._apply_threshold)
        adjust_layout.addWidget(self.btn_threshold, 0, 1)

        self.btn_rotate = ProcessingButton("Rotate", "Rotate image")
        self.btn_rotate.clicked.connect(self._apply_rotate)
        adjust_layout.addWidget(self.btn_rotate, 1, 0)

        self.btn_flip = ProcessingButton("Flip", "Flip image")
        self.btn_flip.clicked.connect(self._apply_flip)
        adjust_layout.addWidget(self.btn_flip, 1, 1)

        self.btn_resize = ProcessingButton("Resize", "Resize image")
        self.btn_resize.clicked.connect(self._apply_resize)
        adjust_layout.addWidget(self.btn_resize, 2, 0)

        self.btn_noise = ProcessingButton("Add Noise", "Add noise to image")
        self.btn_noise.clicked.connect(self._apply_noise)
        adjust_layout.addWidget(self.btn_noise, 2, 1)

        adjust_group.setLayout(adjust_layout)
        button_layout.addWidget(adjust_group)

        # Advanced
        advanced_group = QGroupBox(_("Advanced"))
        advanced_group.setStyleSheet(color_group.styleSheet())
        advanced_layout = QGridLayout()

        self.btn_bg_blur = ProcessingButton("BG Blur", "Blur background")
        self.btn_bg_blur.clicked.connect(self._apply_bg_blur)
        advanced_layout.addWidget(self.btn_bg_blur, 0, 0)

        advanced_group.setLayout(advanced_layout)
        button_layout.addWidget(advanced_group)

        # OCR Text Processing
        ocr_group = QGroupBox(_("OCR Text Processing"))
        ocr_group.setStyleSheet(color_group.styleSheet())
        ocr_layout = QGridLayout()

        self.btn_ocr_denoise = ProcessingButton("OCR Denoise", "Denoise for OCR")
        self.btn_ocr_denoise.clicked.connect(self._apply_ocr_denoise)
        ocr_layout.addWidget(self.btn_ocr_denoise, 0, 0)

        self.btn_ocr_binarize = ProcessingButton("OCR Binarize", "Binarize for OCR")
        self.btn_ocr_binarize.clicked.connect(self._apply_ocr_binarize)
        ocr_layout.addWidget(self.btn_ocr_binarize, 0, 1)

        self.btn_ocr_detect = ProcessingButton("Text Detection", "Detect text regions")
        self.btn_ocr_detect.clicked.connect(self._apply_ocr_detect)
        ocr_layout.addWidget(self.btn_ocr_detect, 1, 0)

        self.btn_ocr_deskew = ProcessingButton("Deskew", "Deskew text image")
        self.btn_ocr_deskew.clicked.connect(self._apply_ocr_deskew)
        ocr_layout.addWidget(self.btn_ocr_deskew, 1, 1)

        self.btn_ocr_recognize = ProcessingButton("OCR Recognize", "Recognize text")
        self.btn_ocr_recognize.clicked.connect(self._apply_ocr_recognize)
        ocr_layout.addWidget(self.btn_ocr_recognize, 2, 0, 1, 2)

        # Character recognition button (new)
        self.btn_char_recognize = ProcessingButton("Character Recognition", "Detect and recognize individual characters")
        self.btn_char_recognize.clicked.connect(self._apply_character_recognition)
        ocr_layout.addWidget(self.btn_char_recognize, 3, 0, 1, 2)

        # Table recognition button
        self.btn_table_recognize = ProcessingButton("Table Recognition", "Detect table grid using projections")
        self.btn_table_recognize.clicked.connect(self._apply_table_recognition)
        ocr_layout.addWidget(self.btn_table_recognize, 4, 0, 1, 2)

        # Custom projection button
        self.btn_custom_projection = ProcessingButton("Custom Projection", "Custom Projection")
        self.btn_custom_projection.clicked.connect(self._apply_custom_projection)
        ocr_layout.addWidget(self.btn_custom_projection, 5, 0, 1, 2)

        ocr_group.setLayout(ocr_layout)
        button_layout.addWidget(ocr_group)

        button_layout.addStretch()
        scroll.setWidget(button_container)
        layout.addWidget(scroll, 1)

        # Action buttons
        action_layout = QHBoxLayout()

        self.btn_undo = QPushButton(_("Undo"))
        self.btn_undo.setShortcut(QKeySequence("Ctrl+Z"))
        self.btn_undo.clicked.connect(self._undo)
        action_layout.addWidget(self.btn_undo)

        self.btn_redo = QPushButton(_("Redo"))
        self.btn_redo.setShortcut(QKeySequence("Ctrl+Y"))
        self.btn_redo.clicked.connect(self._redo)
        action_layout.addWidget(self.btn_redo)

        layout.addLayout(action_layout)

        # Save button
        self.btn_save = QPushButton(_("Save Image"))
        self.btn_save.setMinimumHeight(40)
        self.btn_save.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2ecc71;
            }
            QPushButton:disabled {
                background-color: #3d3d3d;
                color: #888888;
            }
        """)
        self.btn_save.clicked.connect(self._save_image)
        layout.addWidget(self.btn_save)

        return panel

    def _create_menus(self):
        """Create menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu(_("File"))

        self.open_action = QAction(_("Open Image..."), self)
        self.open_action.setShortcut(QKeySequence("Ctrl+O"))
        self.open_action.triggered.connect(self._open_image)
        file_menu.addAction(self.open_action)

        self.save_action = QAction(_("Save"), self)
        self.save_action.setShortcut(QKeySequence("Ctrl+S"))
        self.save_action.triggered.connect(self._save_image)
        file_menu.addAction(self.save_action)

        self.save_as_action = QAction(_("Save As..."), self)
        self.save_as_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.save_as_action.triggered.connect(self._save_image_as)
        file_menu.addAction(self.save_as_action)

        file_menu.addSeparator()

        exit_action = QAction(_("Exit"), self)
        exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Edit menu
        edit_menu = menubar.addMenu(_("Edit"))

        self.lang_action = QAction(_("Switch Language"), self)
        self.lang_action.triggered.connect(self._switch_language)
        edit_menu.addAction(self.lang_action)

        # View menu
        view_menu = menubar.addMenu(_("View"))

        self.fit_action = QAction(_("Fit to Window"), self)
        self.fit_action.setShortcut(QKeySequence("Ctrl+F"))
        self.fit_action.triggered.connect(self.image_view.fit_to_window)
        view_menu.addAction(self.fit_action)

        self.reset_zoom_action = QAction(_("Reset Zoom"), self)
        self.reset_zoom_action.setShortcut(QKeySequence("Ctrl+0"))
        self.reset_zoom_action.triggered.connect(self.image_view.reset_zoom)
        view_menu.addAction(self.reset_zoom_action)

        self.zoom_in_action = QAction(_("Zoom In"), self)
        self.zoom_in_action.setShortcut(QKeySequence("Ctrl++"))
        self.zoom_in_action.triggered.connect(lambda checked: self.image_view.zoom_in())
        view_menu.addAction(self.zoom_in_action)

        self.zoom_out_action = QAction(_("Zoom Out"), self)
        self.zoom_out_action.setShortcut(QKeySequence("Ctrl+-"))
        self.zoom_out_action.triggered.connect(lambda checked: self.image_view.zoom_out())
        view_menu.addAction(self.zoom_out_action)

        view_menu.addSeparator()

        # History menu
        self.history_action = QAction(_("View History..."), self)
        self.history_action.setShortcut(QKeySequence("Ctrl+H"))
        self.history_action.triggered.connect(self._show_history)
        view_menu.addAction(self.history_action)

        # Help menu
        help_menu = menubar.addMenu(_("Help"))

        about_action = QAction(_("About"), self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _create_toolbar(self):
        """Create toolbar."""
        # Main toolbar
        toolbar = QToolBar(_("Main Toolbar"))
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        toolbar.addAction(self.open_action)
        toolbar.addAction(self.save_action)
        toolbar.addSeparator()
        toolbar.addAction(self.zoom_in_action)
        toolbar.addAction(self.zoom_out_action)
        toolbar.addAction(self.fit_action)
        toolbar.addSeparator()
        toolbar.addAction(self.history_action)

        # Tools toolbar
        self._create_tools_toolbar()

    def _create_tools_toolbar(self):
        """Create tools toolbar for drawing, crop, and eraser."""
        tools_toolbar = QToolBar(_("Tools"))
        tools_toolbar.setMovable(False)
        self.addToolBar(tools_toolbar)

        # Crop/Screenshot tool
        print(_("Crop"))
        self.crop_action = QAction(_("Crop"), self)
        self.crop_action.setCheckable(True)
        self.crop_action.setToolTip(_("Select region to crop"))
        self.crop_action.triggered.connect(self._on_crop_tool)
        tools_toolbar.addAction(self.crop_action)

        tools_toolbar.addSeparator()

        # Draw tool
        self.draw_action = QAction(_("Draw"), self)
        self.draw_action.setCheckable(True)
        self.draw_action.setToolTip(_("Draw on image"))
        self.draw_action.triggered.connect(self._on_draw_tool)
        tools_toolbar.addAction(self.draw_action)

        # Brush size selector
        self.brush_size_combo = QComboBox()
        self.brush_size_combo.setToolTip(_("Brush size"))
        for size in ImageViewWidget.BRUSH_SIZES:
            self.brush_size_combo.addItem(f"{size}px", size)
        self.brush_size_combo.setCurrentIndex(2)  # Default 4px
        self.brush_size_combo.currentIndexChanged.connect(self._on_brush_size_changed)
        tools_toolbar.addWidget(self.brush_size_combo)

        # Color buttons
        self.color_buttons = []
        for i, color in enumerate(ImageViewWidget.DRAW_COLORS):
            btn = QPushButton()
            btn.setFixedSize(24, 24)
            btn.setStyleSheet(f"background-color: {color.name()}; border: 2px solid #888888;")
            btn.setToolTip(_("Select color"))
            btn.clicked.connect(lambda checked, idx=i: self._on_color_selected(idx))
            tools_toolbar.addWidget(btn)
            self.color_buttons.append(btn)

        # Custom color button
        self.custom_color_btn = QPushButton("...")
        self.custom_color_btn.setFixedSize(24, 24)
        self.custom_color_btn.setToolTip(_("Custom color"))
        self.custom_color_btn.clicked.connect(self._on_custom_color)
        tools_toolbar.addWidget(self.custom_color_btn)

        # Highlight current color (default: first)
        self._selected_color_index = 0
        self._update_color_buttons()

        tools_toolbar.addSeparator()

        # Eraser tool
        self.eraser_action = QAction(_("Eraser"), self)
        self.eraser_action.setCheckable(True)
        self.eraser_action.setToolTip(_("Eraser tool"))
        self.eraser_action.triggered.connect(self._on_eraser_tool)
        tools_toolbar.addAction(self.eraser_action)

        # Eraser size
        self.eraser_size_combo = QComboBox()
        self.eraser_size_combo.setToolTip(_("Eraser size"))
        for size in [8, 16, 24, 32, 48, 64, 96]:
            self.eraser_size_combo.addItem(f"{size}px", size)
        self.eraser_size_combo.setCurrentIndex(1)  # Default 16px
        self.eraser_size_combo.currentIndexChanged.connect(self._on_eraser_size_changed)
        tools_toolbar.addWidget(self.eraser_size_combo)

        tools_toolbar.addSeparator()

        # Clear drawings button
        self.clear_draw_action = QAction(_("Clear Draw"), self)
        self.clear_draw_action.setToolTip(_("Clear all drawings"))
        self.clear_draw_action.triggered.connect(self._on_clear_drawings)
        tools_toolbar.addAction(self.clear_draw_action)

        tools_toolbar.addSeparator()

        # Connect image_view crop buttons
        self.image_view.crop_confirm_btn.clicked.connect(self._on_crop_confirmed)
        self.image_view.crop_cancel_btn.clicked.connect(self._on_crop_cancelled)

        # Connect signals
        self.image_view.crop_completed.connect(self._on_crop_completed)
        self.image_view.crop_rect_ready.connect(self._update_crop_buttons_visibility)
        self.image_view.drawing_completed.connect(self._on_drawing_completed)
        self.image_view.image_clicked.connect(self._on_image_clicked)

        print(f"DEBUG: Tools toolbar setup complete")

    def _on_crop_tool(self, checked):
        """Handle crop tool activation."""
        if checked:
            self.draw_action.setChecked(False)
            self.eraser_action.setChecked(False)
            self.image_view.set_mode(ImageViewWidget.MODE_CROP)
            # Show confirm/cancel buttons
            self._update_crop_buttons_visibility()
        else:
            self.image_view.set_mode(ImageViewWidget.MODE_VIEW)
            self.image_view.cancel_crop()
            # Hide confirm/cancel buttons
            self._update_crop_buttons_visibility()

    def _update_crop_buttons_visibility(self):
        """Update crop button visibility based on crop state."""
        has_crop_rect = self.image_view._crop_rect_final is not None
        is_crop_mode = self.crop_action.isChecked()

        # Show/hide buttons in image view
        self.image_view.show_crop_buttons(is_crop_mode)
        # Enable confirm button only when rect exists
        self.image_view.set_crop_confirm_enabled(has_crop_rect)

    def _on_crop_confirmed(self):
        """Handle crop confirmation."""
        if self.image_view._crop_rect_final:
            self.image_view.apply_crop()
            self.crop_action.setChecked(False)
            self.image_view.set_mode(ImageViewWidget.MODE_VIEW)
            self._update_crop_buttons_visibility()

    def _on_crop_cancelled(self):
        """Handle crop cancellation."""
        self.image_view.cancel_crop()
        self._update_crop_buttons_visibility()

    def _on_crop_completed(self, crop_rect):
        """Handle crop completion."""
        # Save to history
        image = self.image_view.get_image()
        if image is not None:
            self.history_manager.add_operation(image, _("Crop"),
                f"Cropped to {image.shape[1]}x{image.shape[0]}")
            self.statusbar.showMessage(_("Crop applied"))

    def _on_draw_tool(self, checked):
        """Handle draw tool activation."""
        if checked:
            self.crop_action.setChecked(False)
            self.eraser_action.setChecked(False)
            self.image_view.set_mode(ImageViewWidget.MODE_DRAW)
        else:
            self.image_view.set_mode(ImageViewWidget.MODE_VIEW)

    def _on_eraser_tool(self, checked):
        """Handle eraser tool activation."""
        if checked:
            self.crop_action.setChecked(False)
            self.draw_action.setChecked(False)
            self.image_view.set_mode(ImageViewWidget.MODE_ERASER)
        else:
            self.image_view.set_mode(ImageViewWidget.MODE_VIEW)

    def _on_brush_size_changed(self, index):
        """Handle brush size change."""
        self.image_view.set_brush_size(index)

    def _on_color_selected(self, index):
        """Handle color selection."""
        self._selected_color_index = index
        self.image_view.set_color(index)
        self._update_color_buttons()

    def _update_color_buttons(self):
        """Update color button styles to show selection."""
        for i, btn in enumerate(self.color_buttons):
            color = ImageViewWidget.DRAW_COLORS[i]
            if i == self._selected_color_index:
                btn.setStyleSheet(f"background-color: {color.name()}; border: 3px solid #ffffff;")
            else:
                btn.setStyleSheet(f"background-color: {color.name()}; border: 2px solid #888888;")

    def _on_custom_color(self):
        """Handle custom color selection."""
        color = QColorDialog.getColor(self.image_view.get_color(), self)
        if color.isValid():
            self.image_view.set_custom_color(color)
            self.color_buttons[self._selected_color_index].setStyleSheet(
                f"background-color: {color.name()}; border: 3px solid #ffffff;")

    def _on_eraser_size_changed(self, index):
        """Handle eraser size change."""
        size = self.eraser_size_combo.currentData()
        self.image_view.set_eraser_size(size)

    def _on_clear_drawings(self):
        """Clear all drawings."""
        self.image_view.clear_drawings()
        self.statusbar.showMessage(_("Drawings cleared"))

    def _on_drawing_completed(self):
        """Handle drawing completion."""
        # Save drawn image to history
        image = self.image_view.get_image()
        if image is not None:
            self.history_manager.add_operation(image.copy(), _("Draw"),
                _("Drawing applied"))
            self.statusbar.showMessage(_("Drawing saved"))

    def _create_statusbar(self):
        """Create status bar."""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage(_("Ready"))

    def _connect_signals(self):
        """Connect signals."""
        self.history_manager.register_observer(self._on_history_changed)

    def resizeEvent(self, event):
        """Handle resize event to update crop button position."""
        super().resizeEvent(event)
        if hasattr(self, 'image_view') and self.image_view:
            self.image_view.update_crop_buttons_position()

    def _on_history_changed(self):
        """Handle history changes."""
        # Update image display first
        current_image = self.history_manager.get_current_image()
        if current_image is not None:
            self.image_view.set_image(current_image)
            self.image_view.fit_to_window()
            info = ImageProcessor.get_image_info(current_image)
            self.image_info.update_info(info)
        # Then update UI state (after image is set)
        self._update_ui_state()

    def _update_ui_state(self):
        """Update UI state based on current conditions."""
        has_image = self.image_view.has_image()
        can_undo = self.history_manager.can_undo()
        can_redo = self.history_manager.can_redo()

        # Enable/disable actions
        self.save_action.setEnabled(has_image)
        self.save_as_action.setEnabled(has_image)
        self.fit_action.setEnabled(has_image)
        self.reset_zoom_action.setEnabled(has_image)
        self.zoom_in_action.setEnabled(has_image)
        self.zoom_out_action.setEnabled(has_image)
        self.history_action.setEnabled(has_image)

        # Enable/disable tool actions
        self.crop_action.setEnabled(has_image)
        self.draw_action.setEnabled(has_image)
        self.eraser_action.setEnabled(has_image)
        self.clear_draw_action.setEnabled(has_image)

        # Update crop buttons visibility and state
        if has_image:
            self._update_crop_buttons_visibility()

        # Enable/disable processing buttons
        processing_buttons = [
            self.btn_gray, self.btn_hsv, self.btn_lab, self.btn_invert,
            self.btn_sepia, self.btn_cartoon, self.btn_blur, self.btn_median,
            self.btn_sharpen, self.btn_emboss, self.btn_bilateral, self.btn_hist_eq,
            self.btn_canny, self.btn_sobel, self.btn_laplacian, self.btn_scharr,
            self.btn_erode, self.btn_dilate, self.btn_open, self.btn_close,
            self.btn_brightness, self.btn_threshold, self.btn_rotate, self.btn_flip,
            self.btn_resize, self.btn_noise, self.btn_bg_blur, self.btn_save,
            self.btn_ocr_denoise, self.btn_ocr_binarize, self.btn_ocr_detect,
            self.btn_ocr_deskew, self.btn_ocr_recognize, self.btn_char_recognize,
            self.btn_table_recognize
        ]
        for btn in processing_buttons:
            btn.setEnabled(has_image)

        self.btn_undo.setEnabled(can_undo)
        self.btn_redo.setEnabled(can_redo)

    def _open_image(self):
        """Open an image file."""
        dialog_title = _("Open Image")
        file_filter = f"{_('Images')} (*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp);;{_('All Files')} (*)"
        file_path, a = QFileDialog.getOpenFileName(
            self,
            dialog_title,
            "",
            file_filter
        )

        if file_path:
            try:
                # Use imdecode to support Unicode paths (Chinese, etc.)
                image = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Could not load image")

                self.current_file_path = file_path
                self.history_manager.initialize(image, f"{_('Loaded')}: {os.path.basename(file_path)}")
                self.statusbar.showMessage(f"{_('Opened')}: {file_path}")

            except Exception as e:
                QMessageBox.critical(self, _("Error"), f"{_('Failed to open image')}: {str(e)}")

    def _save_image(self):
        """Save the current image."""
        if self.current_file_path:
            self._save_to_path(self.current_file_path)
        else:
            self._save_image_as()

    def _save_image_as(self):
        """Save image with a new file name."""
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            _("Save Image"),
            "",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp);;TIFF (*.tiff *.tif);;WebP (*.webp)"
        )

        if file_path:
            self._save_to_path(file_path)

    def _save_to_path(self, file_path: str):
        """Save current image to the specified path."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        try:
            # Use imencode + tofile to support Unicode paths (Chinese, etc.)
            ext = os.path.splitext(file_path)[1].lower()
            if ext in ['.jpg', '.jpeg']:
                success, buffer = cv2.imencode('.jpg', image)
            elif ext == '.png':
                success, buffer = cv2.imencode('.png', image)
            elif ext == '.bmp':
                success, buffer = cv2.imencode('.bmp', image)
            elif ext in ['.tiff', '.tif']:
                success, buffer = cv2.imencode('.tiff', image)
            elif ext == '.webp':
                success, buffer = cv2.imencode('.webp', image)
            else:
                success, buffer = cv2.imencode('.png', image)

            if success:
                buffer.tofile(file_path)
                self.statusbar.showMessage(f"{_('Saved')}: {file_path}")
                # Add to history
                self.history_manager.add_operation(
                    image, _("Save"), f"{_('Saved to')} {os.path.basename(file_path)}"
                )
            else:
                raise ValueError("Failed to encode image")
        except Exception as e:
            QMessageBox.critical(self, _("Error"), f"{_('Failed to save image')}: {str(e)}")

    def _undo(self):
        """Undo last operation."""
        self.history_manager.undo()

    def _redo(self):
        """Redo last undone operation."""
        self.history_manager.redo()

    def _show_history(self):
        """Show history dialog."""
        dialog = HistoryViewerDialog(self.history_manager, self)
        dialog.exec()

    def _retranslate_ui(self):
        """Update all UI text after language change."""
        # Update window title
        self.setWindowTitle(_("OpenCV Image Processor"))

        # Update menu titles
        menubar = self.menuBar()
        for menu in menubar.findChildren(QMenu):
            if menu.title() == "File" or menu.title() == "文件":
                menu.setTitle(_("File"))
            elif menu.title() == "Edit" or menu.title() == "编辑":
                menu.setTitle(_("Edit"))
            elif menu.title() == "View" or menu.title() == "视图":
                menu.setTitle(_("View"))
            elif menu.title() == "Help" or menu.title() == "帮助":
                menu.setTitle(_("Help"))

        # Update actions
        self.open_action.setText(_("Open Image..."))
        self.save_action.setText(_("Save"))
        self.save_as_action.setText(_("Save As..."))
        self.lang_action.setText(_("Switch Language"))
        self.fit_action.setText(_("Fit to Window"))
        self.reset_zoom_action.setText(_("Reset Zoom"))
        self.zoom_in_action.setText(_("Zoom In"))
        self.zoom_out_action.setText(_("Zoom Out"))
        self.history_action.setText(_("View History..."))

        # Update toolbar
        toolbar = self.findChild(QToolBar)
        if toolbar:
            toolbar.setWindowTitle(_("Main Toolbar"))

        # Update status bar
        self.statusbar.showMessage(_("Ready"))

        # Update buttons
        self.btn_undo.setText(_("Undo"))
        self.btn_redo.setText(_("Redo"))
        self.btn_save.setText(_("Save Image"))

        # Update group box titles (by finding them)
        for group in self.findChildren(QGroupBox):
            title = group.title()
            if title in ["Color Operations", "颜色操作"]:
                group.setTitle(_("Color Operations"))
            elif title in ["Filters", "滤镜"]:
                group.setTitle(_("Filters"))
            elif title in ["Edge Detection", "边缘检测"]:
                group.setTitle(_("Edge Detection"))
            elif title in ["Morphological Operations", "形态学操作"]:
                group.setTitle(_("Morphological Operations"))
            elif title in ["Adjustments", "调整"]:
                group.setTitle(_("Adjustments"))
            elif title in ["Advanced", "高级"]:
                group.setTitle(_("Advanced"))

        # Update processing buttons
        self.btn_gray.setText(_("Grayscale"))
        self.btn_hsv.setText(_("HSV"))
        self.btn_lab.setText(_("LAB"))
        self.btn_invert.setText(_("Invert"))
        self.btn_sepia.setText(_("Sepia"))
        self.btn_cartoon.setText(_("Cartoon"))
        self.btn_blur.setText(_("Gaussian Blur"))
        self.btn_median.setText(_("Median"))
        self.btn_sharpen.setText(_("Sharpen"))
        self.btn_emboss.setText(_("Emboss"))
        self.btn_bilateral.setText(_("Bilateral"))
        self.btn_hist_eq.setText(_("Hist Equalize"))
        self.btn_canny.setText(_("Canny"))
        self.btn_sobel.setText(_("Sobel"))
        self.btn_laplacian.setText(_("Laplacian"))
        self.btn_scharr.setText(_("Scharr"))
        self.btn_erode.setText(_("Erosion"))
        self.btn_dilate.setText(_("Dilation"))
        self.btn_open.setText(_("Opening"))
        self.btn_close.setText(_("Closing"))
        self.btn_brightness.setText(_("Brightness"))
        self.btn_threshold.setText(_("Threshold"))

        # Update OCR group box
        for group in self.findChildren(QGroupBox):
            if group.title() in ["OCR Text Processing", "OCR文字处理"]:
                group.setTitle(_("OCR Text Processing"))

        self.btn_ocr_denoise.setText(_("OCR Denoise"))
        self.btn_ocr_binarize.setText(_("OCR Binarize"))
        self.btn_ocr_detect.setText(_("Text Detection"))
        self.btn_ocr_deskew.setText(_("Deskew"))
        self.btn_ocr_recognize.setText(_("OCR Recognize"))
        self.btn_char_recognize.setText(_("Character Recognition"))
        self.btn_rotate.setText(_("Rotate"))
        self.btn_flip.setText(_("Flip"))
        self.btn_resize.setText(_("Resize"))
        self.btn_noise.setText(_("Add Noise"))
        self.btn_bg_blur.setText(_("BG Blur"))

    def _switch_language(self):
        """Switch application language."""
        dialog = LanguageDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            new_lang = dialog.get_selected_language()
            if new_lang != get_language():
                set_language(new_lang)
                self._retranslate_ui()
                QMessageBox.information(self, _("Language"),
                    _("Language changed successfully."))

    def _show_about(self):
        """Show about dialog."""
        QMessageBox.about(self, _("About"),
            f"{_('OpenCV Image Processor')}\n\n"
            f"{_('A powerful image processing application built with PyQt6 and OpenCV.')}\n\n"
            f"{_('Features:')}\n"
            f"- {_('File upload and display')}\n"
            f"- {_('Various OpenCV image processing operations')}\n"
            f"- {_('Complete history tracking with tree view')}\n"
            f"- {_('Undo/Redo support')}\n\n"
            f"{_('Created with PyQt6 and OpenCV')}"
        )

    # Processing operations
    def _apply_color_space(self, color_space: ColorSpace):
        """Apply color space conversion."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.convert_color_space(image, color_space)
        self.history_manager.add_operation(result, _(color_space.value), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_invert(self):
        """Apply color inversion."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.invert_image(image)
        self.history_manager.add_operation(result, _("Invert"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_sepia(self):
        """Apply sepia effect."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.apply_sepia(image)
        self.history_manager.add_operation(result, _("Sepia"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_cartoon(self):
        """Apply cartoon effect."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.apply_cartoon_effect(image)
        self.history_manager.add_operation(result, _("Cartoon"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_blur(self):
        """Apply Gaussian blur."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        # Show parameter dialog
        dialog = ParameterDialog("Gaussian Blur", [
            {"name": "Kernel Size", "type": "int", "min": 1, "max": 51, "default": 5}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.apply_filter(
                image, FilterType.BLUR, values["Kernel Size"]
            )
            self.history_manager.add_operation(result, _("Gaussian Blur"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_median(self):
        """Apply median filter."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Median Filter", [
            {"name": "Kernel Size", "type": "int", "min": 1, "max": 51, "default": 5}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.apply_filter(
                image, FilterType.MEDIAN, values["Kernel Size"]
            )
            self.history_manager.add_operation(result, _("Median"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_sharpen(self):
        """Apply sharpen filter."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.apply_sharpen(image)
        self.history_manager.add_operation(result, _("Sharpen"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_emboss(self):
        """Apply emboss effect."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.apply_emboss(image)
        self.history_manager.add_operation(result, _("Emboss"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_bilateral(self):
        """Apply bilateral filter."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Bilateral Filter", [
            {"name": "Kernel Size", "type": "int", "min": 1, "max": 51, "default": 9}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.apply_filter(
                image, FilterType.BILATERAL, values["Kernel Size"]
            )
            self.history_manager.add_operation(result, _("Bilateral"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_hist_eq(self):
        """Apply histogram equalization."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.apply_histogram_equalization(image)
        self.history_manager.add_operation(result, _("Hist Equalize"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_canny(self):
        """Apply Canny edge detection."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Canny Edge Detection", [
            {"name": "Threshold 1", "type": "int", "min": 0, "max": 500, "default": 100},
            {"name": "Threshold 2", "type": "int", "min": 0, "max": 500, "default": 200}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.detect_edges(
                image, EdgeType.CANNY, values["Threshold 1"], values["Threshold 2"]
            )
            self.history_manager.add_operation(result, _("Canny"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_sobel(self):
        """Apply Sobel edge detection."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.detect_edges(image, EdgeType.SOBEL)
        self.history_manager.add_operation(result, _("Sobel"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_laplacian(self):
        """Apply Laplacian edge detection."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.detect_edges(image, EdgeType.LAPLACIAN)
        self.history_manager.add_operation(result, _("Laplacian"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_scharr(self):
        """Apply Scharr edge detection."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.detect_edges(image, EdgeType.SCHARR)
        self.history_manager.add_operation(result, _("Scharr"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_erode(self):
        """Apply erosion."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Erosion", [
            {"name": "Kernel Size", "type": "int", "min": 1, "max": 51, "default": 5},
            {"name": "Iterations", "type": "int", "min": 1, "max": 10, "default": 1}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.apply_morphology(
                image, MorphType.ERODE, values["Kernel Size"], values["Iterations"]
            )
            self.history_manager.add_operation(result, _("Erosion"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_dilate(self):
        """Apply dilation."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Dilation", [
            {"name": "Kernel Size", "type": "int", "min": 1, "max": 51, "default": 5},
            {"name": "Iterations", "type": "int", "min": 1, "max": 10, "default": 1}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.apply_morphology(
                image, MorphType.DILATE, values["Kernel Size"], values["Iterations"]
            )
            self.history_manager.add_operation(result, _("Dilation"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_open(self):
        """Apply morphological opening."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Opening", [
            {"name": "Kernel Size", "type": "int", "min": 1, "max": 51, "default": 5}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.apply_morphology(
                image, MorphType.OPEN, values["Kernel Size"]
            )
            self.history_manager.add_operation(result, _("Opening"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_close(self):
        """Apply morphological closing."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Closing", [
            {"name": "Kernel Size", "type": "int", "min": 1, "max": 51, "default": 5}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.apply_morphology(
                image, MorphType.CLOSE, values["Kernel Size"]
            )
            self.history_manager.add_operation(result, _("Closing"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_brightness(self):
        """Apply brightness/contrast adjustment."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Brightness & Contrast", [
            {"name": "Brightness", "type": "int", "min": -100, "max": 100, "default": 0},
            {"name": "Contrast", "type": "float", "min": 0.5, "max": 3.0, "default": 1.0}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.adjust_brightness_contrast(
                image, values["Brightness"], values["Contrast"]
            )
            self.history_manager.add_operation(result, _("Brightness"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_threshold(self):
        """Apply threshold."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Threshold", [
            {"name": "Threshold Value", "type": "int", "min": 0, "max": 255, "default": 127}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.apply_threshold(
                image, values["Threshold Value"]
            )
            self.history_manager.add_operation(result, _("Threshold"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_rotate(self):
        """Apply rotation."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Rotate", [
            {"name": "Angle", "type": "float", "min": -360, "max": 360, "default": 90}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.rotate_image(image, values["Angle"])
            self.history_manager.add_operation(result, _("Rotate"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_flip(self):
        """Apply flip."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Flip", [
            {"name": "Direction", "type": "choice",
             "choices": ["Horizontal", "Vertical", "Both"], "default": "Horizontal"}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            direction = values["Direction"]
            if direction == _("Horizontal"):
                flip_code = 1
            elif direction == _("Vertical"):
                flip_code = 0
            else:
                flip_code = -1

            result, description = ImageProcessor.flip_image(image, flip_code)
            self.history_manager.add_operation(result, _("Flip"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_resize(self):
        """Apply resize."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Resize", [
            {"name": "Width", "type": "int", "min": 1, "max": 10000, "default": image.shape[1]},
            {"name": "Height", "type": "int", "min": 1, "max": 10000, "default": image.shape[0]}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.resize_image(
                image, values["Width"], values["Height"]
            )
            self.history_manager.add_operation(result, _("Resize"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_noise(self):
        """Apply noise."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Add Noise", [
            {"name": "Type", "type": "choice",
             "choices": ["gaussian", "salt_pepper"], "default": "gaussian"},
            {"name": "Intensity", "type": "float", "min": 0.001, "max": 0.5, "default": 0.01}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.add_noise(
                image, values["Type"], values["Intensity"]
            )
            self.history_manager.add_operation(result, _("Add Noise"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_bg_blur(self):
        """Apply background blur."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Background Blur", [
            {"name": "Blur Strength", "type": "int", "min": 3, "max": 51, "default": 21}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.blur_background(
                image, values["Blur Strength"]
            )
            self.history_manager.add_operation(result, _("BG Blur"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    # ========== OCR Text Processing Methods ==========

    def _apply_ocr_denoise(self):
        """Apply denoising for OCR."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("OCR Denoise", [
            {"name": "Strength", "type": "int", "min": 1, "max": 30, "default": 10}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.denoise_for_ocr(
                image, values["Strength"]
            )
            self.history_manager.add_operation(result, _("OCR Denoise"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_ocr_binarize(self):
        """Apply binarization for OCR."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("OCR Binarize", [
            {"name": "Method", "type": "choice",
             "choices": ["otsu", "adaptive_mean", "adaptive_gaussian", "sauvola"],
             "default": "otsu"},
            {"name": "Block Size", "type": "int", "min": 3, "max": 51, "default": 11}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, description = ImageProcessor.binarize_for_ocr(
                image, values["Method"], values["Block Size"], 2
            )
            self.history_manager.add_operation(result, _("OCR Binarize"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_ocr_detect(self):
        """Detect text regions."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("Text Detection", [
            {"name": "Min Area", "type": "int", "min": 10, "max": 1000, "default": 100},
            {"name": "Max Regions", "type": "int", "min": 1, "max": 50, "default": 20}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            result, regions, description = ImageProcessor.detect_text_regions(
                image, values["Min Area"], values["Max Regions"]
            )

            # Store regions for later cropping
            self._detected_text_regions = regions

            self.history_manager.add_operation(result, _("Text Detection"), description)
            self.statusbar.showMessage(f"{_('Applied')}: {description} - {len(regions)} regions found")

    def _apply_ocr_deskew(self):
        """Deskew text image."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        result, description = ImageProcessor.deskew_text(image)
        self.history_manager.add_operation(result, _("Deskew"), description)
        self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_ocr_recognize(self):
        """Recognize text using OCR."""
        image = self.history_manager.get_current_image()
        if image is None:
            return

        dialog = ParameterDialog("OCR Recognize", [
            {"name": "Engine", "type": "choice",
            "choices": ["easyocr", "tesseract", "paddle"],
            "default": "easyocr"},
            {"name": "Language", "type": "choice",
            "choices": ["ch_sim+en", "en", "ch_sim"],
            "default": "ch_sim+en"}
        ], self)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            values = dialog.get_values()
            self.statusbar.showMessage(_("Running OCR..."))

            text, result_image, description = ImageProcessor.recognize_text(
                image, values["Engine"], values["Language"]
            )

            # Save result image
            self.history_manager.add_operation(result_image, _("OCR Recognize"), description)

            # Show recognized text in a dialog
            from PyQt6.QtWidgets import QTextEdit
            text_dialog = QDialog(self)
            text_dialog.setWindowTitle(_("OCR Result"))
            text_dialog.setMinimumSize(600, 400)
            layout = QVBoxLayout(text_dialog)

            text_edit = QTextEdit()
            text_edit.setPlainText(text)
            text_edit.setReadOnly(True)
            layout.addWidget(text_edit)

            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(text_dialog.reject)
            layout.addWidget(buttons)

            text_dialog.exec()
            self.statusbar.showMessage(f"{_('Applied')}: {description}")

    def _apply_character_recognition(self):
        """Image region detection using interactive horizontal and vertical projections."""
        image = self.history_manager.get_current_image()
        if image is None:
            QMessageBox.warning(self, _("Warning"), _("Please load an image first"))
            return

        # Launch interactive dialog
        from ui.character_recognition_dialog import InteractiveRecognitionDialog
        dialog = InteractiveRecognitionDialog(image, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            result_image, rows, regions = dialog.get_result()

            # Add to history
            self.history_manager.add_operation(
                result_image,
                _("Image Recognition"),
                f"Detected {len(rows)} rows, {len(regions)} regions"
            )

            self.statusbar.showMessage(
                _("Image recognition: {rows} rows, {regions} regions detected").format(
                    rows=len(rows), regions=len(regions))
            )

            # Show success message
            self.info_widget.update_info(result_image)
            self.image_view.update_image(result_image)

    def _apply_table_recognition(self):
        """Detect and process multiple tables in the image."""
        image = self.history_manager.get_current_image()
        if image is None:
            QMessageBox.warning(self, _("Warning"), _("Please load an image first"))
            return

        # Show dialog to get thresholds
        dialog = TableRecognitionDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        v_peak_pct, h_peak_pct = dialog.get_values()
        # Use the table recognition controller
        try:
            combined, result = self._table_controller.detect_table(image,v_peak_pct=v_peak_pct,h_peak_pct=h_peak_pct)
            if not result.vertical_lines and not result.horizontal_lines:
                QMessageBox.information(self, _("Info"), _("No table lines found. Try adjusting the thresholds."))
                return
            # Add to history
            self.history_manager.add_operation(
                combined,
                _("Table Recognition"),
                f"v_peak={v_peak_pct}%, h_peak={h_peak_pct}%, "
                f"{len(result.vertical_lines)} vertical, {len(result.horizontal_lines)} horizontal lines")
            # Show results
            msg = f"{ _('Table grid detected') }: {len(result.vertical_lines)} { _('vertical') }, {len(result.horizontal_lines)} { _('horizontal lines') }"
            self.statusbar.showMessage(msg)
            # Detailed info message
            result_msg = f"{ _('=== Table Grid Detection ===') }\n"
            result_msg += f"{ _('Vertical Peak') }: {v_peak_pct}%, { _('Horizontal Peak') }: {h_peak_pct}%\n"
            result_msg += result.get_line_info()
            result_msg += f"\n\n{ _('Click on the image to view projection details') }"
            QMessageBox.information(self, _("Table Recognition Result"), result_msg)
        except Exception as e:
            QMessageBox.critical(self, _("Error"), f"{ _('Table recognition failed') }: {str(e)}")

    def _apply_custom_projection(self):
        """Open custom projection dialog for interactive projection analysis."""
        image = self.history_manager.get_current_image()
        if image is None:
            QMessageBox.warning(self, _("Warning"), _("Please load an image first"))
            return

        try:
            # Show custom projection dialog
            dialog = CustomProjectionDialog(image, self)
            result = dialog.exec()

            if result == QDialog.DialogCode.Accepted:
                # Get settings
                settings = {
                    'projection_type': dialog._projection_type,
                    'peak_threshold': dialog._peak_threshold,
                    'has_secondary': dialog._has_secondary_projection,
                    'secondary_peak_threshold': dialog._secondary_peak_threshold if dialog._has_secondary_projection else None,
                    'border_offset': dialog._border_offset if dialog._has_secondary_projection else None,
                }

                # Add to history (just log the operation, image not modified)
                self.history_manager.add_operation(
                    image.copy(),
                    _("Custom Projection"),
                    f"Type: {settings['projection_type']}, Peak: {settings['peak_threshold']}%"
                )

                self.statusbar.showMessage(_("Custom projection analysis completed"))

        except Exception as e:
            QMessageBox.critical(self, _("Error"), f"{ _('Custom projection failed') }: {str(e)}")

    def _on_image_clicked(self, x, y):
        """Handle image click event to show projection details.
        Layout: Image | Horizontal Projection | Row Regions | Vertical Projection per row
        """
        # Use table controller to handle click
        detail_msg = self._table_controller.handle_image_click(x, y, self)
        if detail_msg and detail_msg != "No table recognition data available":
            QMessageBox.information(self, _("Projection Detail"), detail_msg)
