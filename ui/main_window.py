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
    QProgressBar, QApplication, QScrollBar
)
from PyQt6.QtGui import QAction, QIcon, QKeySequence, QPixmap, QColor
from PyQt6.QtCore import Qt, QSize, pyqtSignal, QThread

from ui.image_view import ImageViewWidget, ImageInfoWidget
from ui.history_dialog import HistoryViewerDialog, ImageDetailDialog
from core.image_processor import ImageProcessor, FilterType, EdgeType, MorphType, ColorSpace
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
        self.setWindowTitle(_("PyQt6 Image Processor"))
        self.setMinimumSize(1200, 800)

        self.history_manager = HistoryManager()
        self.current_file_path: str = None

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
        self.zoom_in_action.triggered.connect(self.image_view.zoom_in)
        view_menu.addAction(self.zoom_in_action)

        self.zoom_out_action = QAction(_("Zoom Out"), self)
        self.zoom_out_action.setShortcut(QKeySequence("Ctrl+-"))
        self.zoom_out_action.triggered.connect(self.image_view.zoom_out)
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

    def _create_statusbar(self):
        """Create status bar."""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage(_("Ready"))

    def _connect_signals(self):
        """Connect signals."""
        self.history_manager.register_observer(self._on_history_changed)

    def _on_history_changed(self):
        """Handle history changes."""
        self._update_ui_state()
        # Update image display
        current_image = self.history_manager.get_current_image()
        if current_image is not None:
            self.image_view.set_image(current_image)
            info = ImageProcessor.get_image_info(current_image)
            self.image_info.update_info(info)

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

        # Enable/disable processing buttons
        processing_buttons = [
            self.btn_gray, self.btn_hsv, self.btn_lab, self.btn_invert,
            self.btn_sepia, self.btn_cartoon, self.btn_blur, self.btn_median,
            self.btn_sharpen, self.btn_emboss, self.btn_bilateral, self.btn_hist_eq,
            self.btn_canny, self.btn_sobel, self.btn_laplacian, self.btn_scharr,
            self.btn_erode, self.btn_dilate, self.btn_open, self.btn_close,
            self.btn_brightness, self.btn_threshold, self.btn_rotate, self.btn_flip,
            self.btn_resize, self.btn_noise, self.btn_bg_blur, self.btn_save
        ]
        for btn in processing_buttons:
            btn.setEnabled(has_image)

        self.btn_undo.setEnabled(can_undo)
        self.btn_redo.setEnabled(can_redo)

    def _open_image(self):
        """Open an image file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            _("Open Image"),
            "",
            f"{_('Images')} (*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp);;{_('All Files')} (*)"
        )

        if file_path:
            try:
                image = cv2.imread(file_path)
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
            success = cv2.imwrite(file_path, image)
            if success:
                self.statusbar.showMessage(f"{_('Saved')}: {file_path}")
                # Add to history
                self.history_manager.add_operation(
                    image, _("Save"), f"{_('Saved to')} {os.path.basename(file_path)}"
                )
            else:
                raise ValueError("Failed to save image")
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

    def _switch_language(self):
        """Switch application language."""
        dialog = LanguageDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            new_lang = dialog.get_selected_language()
            if new_lang != get_language():
                set_language(new_lang)
                QMessageBox.information(self, _("Language"), _("Language changed. Please restart the application to apply changes."))

    def _show_about(self):
        """Show about dialog."""
        QMessageBox.about(self, _("About"),
            f"{_('PyQt6 Image Processor')}\n\n"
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
