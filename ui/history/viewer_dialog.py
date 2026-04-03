"""
History viewer dialog - main dialog for viewing processing history.
"""
from datetime import datetime
import os

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QMessageBox, QTextEdit, QWidget
)
from PyQt6.QtCore import Qt, pyqtSignal

from core.history_manager import HistoryNode, HistoryManager
from core.code_exporter import get_exporter
from translations.i18n import _
from ui.history_flow_widget import BranchTreeWidget
from .tree_widget import HistoryTreeWidget
from translations.i18n import _


class HistoryViewerDialog(QDialog):
    """Dialog for viewing image processing history."""

    history_node_selected = pyqtSignal(object)  # Emits selected HistoryNode

    def __init__(self, history_manager: HistoryManager, parent=None):
        super().__init__(parent)
        self.history_manager = history_manager
        self.setWindowTitle(_("Processing History"))
        self.setMinimumSize(900, 500)
        self._setup_ui()

        # Connect to history changes
        self.history_manager.register_observer(self.refresh)

    def closeEvent(self, event):
        """Clean up when closing."""
        self.history_manager.unregister_observer(self.refresh)
        super().closeEvent(event)

    def _setup_ui(self):
        """Setup the dialog UI."""
        self.setStyleSheet("""
            QDialog {
                background-color: #2d2d2d;
            }
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #5aa0e9;
            }
            QPushButton:disabled {
                background-color: #3d3d3d;
                color: #888888;
            }
            QLabel {
                color: #cccccc;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        # Title
        title = QLabel(f"<b style='color: #4a90d9; font-size: 18px;'>{_('Processing History')}</b>")
        title.setStyleSheet("color: #cccccc; margin-bottom: 10px;")
        layout.addWidget(title)

        # Instructions
        instructions = QLabel(_("Click on any image to view details. The highlighted image is the current state."))
        instructions.setStyleSheet("color: #888888; font-size: 11px; margin-bottom: 10px;")
        layout.addWidget(instructions)

        # Flow view with branches
        self.branch_widget = BranchTreeWidget(self.history_manager)
        self.branch_widget.node_selected.connect(self._on_node_selected)
        layout.addWidget(self.branch_widget)

        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.view_tree_btn = QPushButton(_("View Tree"))
        self.view_tree_btn.clicked.connect(self._show_tree_view)
        button_layout.addWidget(self.view_tree_btn)

        close_btn = QPushButton(_("Close"))
        close_btn.clicked.connect(self.accept)
        button_layout.addWidget(close_btn)

        layout.addLayout(button_layout)

    def refresh(self):
        """Refresh the history view."""
        self.branch_widget.refresh()

    def _on_node_selected(self, node: HistoryNode):
        """Handle node selection from flow view - switch to selected image."""
        # Jump to the selected node and make it current
        self.history_manager.jump_to_node(node)
        # Close the dialog
        self.accept()

    def _show_tree_view(self):
        """Show tree view dialog with export functionality."""
        tree_dialog = HistoryTreeDialog(self.history_manager, self)
        tree_dialog.exec()

    def _switch_to_node(self, node: HistoryNode, dialog_to_close: QDialog = None):
        """Switch to the selected node and close dialogs."""
        self.history_manager.jump_to_node(node)
        # Close the provided dialog first if any
        if dialog_to_close:
            dialog_to_close.accept()
        # Then close the main history dialog
        self.accept()


class HistoryTreeDialog(QDialog):
    """Dialog for viewing and exporting history tree."""

    def __init__(self, history_manager: HistoryManager, parent=None):
        super().__init__(parent)
        self.history_manager = history_manager
        self.setWindowTitle(_("History Tree View"))
        self.setMinimumSize(700, 500)
        self._selected_node = None
        self._setup_ui()

    def _setup_ui(self):
        """Setup the dialog UI."""
        self.setStyleSheet("""
            QDialog {
                background-color: #2d2d2d;
            }
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #5aa0e9;
            }
            QPushButton:disabled {
                background-color: #3d3d3d;
                color: #888888;
            }
            QPushButton#exportBtn {
                background-color: #27ae60;
            }
            QPushButton#exportBtn:hover {
                background-color: #2ecc71;
            }
            QPushButton#exportBtn:disabled {
                background-color: #3d3d3d;
                color: #888888;
            }
            QLabel {
                color: #cccccc;
            }
            QTextEdit {
                background-color: #3d3d3d;
                color: #cccccc;
                border: 1px solid #505050;
                border-radius: 4px;
                font-family: monospace;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        # Title
        title = QLabel(f"<b style='color: #4a90d9; font-size: 18px;'>{_('History Tree View')}</b>")
        title.setStyleSheet("color: #cccccc; margin-bottom: 10px;")
        layout.addWidget(title)

        # Instructions
        instructions = QLabel(_(
            "Click on a node to select it. "
            "Selected node is highlighted. "
            "Export button exports the operation path to the selected node."
        ))
        instructions.setStyleSheet("color: #888888; font-size: 11px; margin-bottom: 10px;")
        layout.addWidget(instructions)

        # Split view: Tree on left, preview on right
        content_layout = QHBoxLayout()

        # Left: Tree view
        tree_container = QWidget()
        tree_layout = QVBoxLayout(tree_container)
        tree_layout.setContentsMargins(0, 0, 0, 0)

        self.tree_widget = HistoryTreeWidget(self.history_manager)
        self.tree_widget.node_selected.connect(self._on_node_selected)
        tree_layout.addWidget(self.tree_widget)

        content_layout.addWidget(tree_container, 2)

        # Right: Selected node info
        info_container = QWidget()
        info_layout = QVBoxLayout(info_container)
        info_layout.setContentsMargins(10, 0, 0, 0)

        self.info_label = QLabel(_("No node selected"))
        self.info_label.setStyleSheet("color: #888888; font-size: 12px;")
        info_layout.addWidget(self.info_label)

        # Path preview
        self.path_preview = QTextEdit()
        self.path_preview.setReadOnly(True)
        self.path_preview.setPlaceholderText(_("Select a node to see the operation path..."))
        self.path_preview.setMaximumHeight(200)
        info_layout.addWidget(self.path_preview)

        info_layout.addStretch()
        content_layout.addWidget(info_container, 1)

        layout.addLayout(content_layout)

        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.export_btn = QPushButton(_("Export as Python"))
        self.export_btn.setObjectName("exportBtn")
        self.export_btn.setEnabled(False)
        self.export_btn.setToolTip(_("Export the operation path as a runnable Python script"))
        self.export_btn.clicked.connect(self._export_operations)
        button_layout.addWidget(self.export_btn)

        close_btn = QPushButton(_("Close"))
        close_btn.clicked.connect(self.accept)
        button_layout.addWidget(close_btn)

        layout.addLayout(button_layout)

    def _on_node_selected(self, node: HistoryNode):
        """Handle node selection - update preview and enable export."""
        self._selected_node = node
        self.export_btn.setEnabled(True)

        # Update info label
        self.info_label.setText(
            f"<b style='color: #4a90d9;'>{_('Selected')}:</b> "
            f"{_(node.operation_name)} ({node.timestamp})"
        )

        # Build path preview
        path = self._get_node_path(node)
        preview_text = []
        preview_text.append(f"{_('Operation Path')} ({len(path)} {_('steps')}):\n")
        preview_text.append("=" * 50 + "\n")

        for i, path_node in enumerate(path):
            indent = "  " * i
            marker = "▶" if path_node.node_id == node.node_id else "└"
            preview_text.append(
                f"{indent}{marker} {i+1}. {_(path_node.operation_name)}\n"
                f"{indent}   {path_node.description[:60]}\n"
            )

        self.path_preview.setPlainText("".join(preview_text))

    def _get_node_path(self, node: HistoryNode) -> list:
        """Get the path from root to the given node."""
        path = []
        current = node
        while current:
            path.append(current)
            current = current.parent
        return list(reversed(path))

    def _export_operations(self):
        """Export the operations path to a runnable Python file using CodeExporter."""
        if not self._selected_node:
            return

        # Get save path - default to .py
        file_path, a = QFileDialog.getSaveFileName(
            self,
            _("Export Operations as Python"),
            f"image_processor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.py",
            f"{_('Python Files')} (*.py);;{_('All Files')} (*)"
        )

        if not file_path:
            return

        try:
            # Get operation path
            path = self._get_node_path(self._selected_node)

            # Extract operation names (skip Load operations)
            operations = [node.operation_name for node in path
                        if node.operation_name not in ['Load', '加载', 'Open Image', '打开图片']]

            # Use CodeExporter to generate code dynamically
            exporter = get_exporter()
            code = exporter.generate_python_script(operations)

            # Write to file
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(code)

            QMessageBox.information(
                self,
                _("Export Complete"),
                f"{_('Python code exported to')}:\n{file_path}\n\n"
                f"{_('Run with')}: python {os.path.basename(file_path)} <image_path>\n\n"
                f"{_('Note')}: {_('This code is dynamically generated from the current project implementation.')}\n"
                f"{_('When the project is updated, re-export to get the latest code.')}"
            )

        except Exception as e:
            QMessageBox.critical(
                self,
                _("Export Failed"),
                f"{_('Failed to export operations')}: {str(e)}"
            )

    def _generate_python_code(self, path: list) -> str:
        """Generate runnable Python code from operation path."""

        # Operation name to code mapping (supports both English and Chinese)
        OPERATION_MAP = {
            # Color operations
            'Grayscale': 'cv2.COLOR_BGR2GRAY',
            '灰度': 'cv2.COLOR_BGR2GRAY',
            'HSV': 'cv2.COLOR_BGR2HSV',
            'LAB': 'cv2.COLOR_BGR2LAB',
            'YUV': 'cv2.COLOR_BGR2YUV',
            'RGB': 'cv2.COLOR_BGR2RGB',
            'Invert': 'cv2.bitwise_not(image)',
            '反色': 'cv2.bitwise_not(image)',
            'Sepia': 'sepia',
            '怀旧': 'sepia',
            'Cartoon': 'cartoon',
            '卡通': 'cartoon',

            # Filters
            'Gaussian Blur': 'gaussian_blur',
            '高斯模糊': 'gaussian_blur',
            'Median': 'median',
            '中值滤波': 'median',
            'Bilateral': 'bilateral',
            '双边滤波': 'bilateral',
            'Sharpen': 'sharpen',
            '锐化': 'sharpen',
            'Emboss': 'emboss',
            '浮雕': 'emboss',
            'Hist Equalize': 'hist_eq',
            '直方图均衡': 'hist_eq',

            # Edge detection
            'Canny': 'canny',
            'Canny边缘': 'canny',
            'Sobel': 'sobel',
            'Sobel边缘': 'sobel',
            'Laplacian': 'laplacian',
            'Laplacian边缘': 'laplacian',
            'Scharr': 'scharr',
            'Scharr边缘': 'scharr',

            # Morphology
            'Erosion': 'erosion',
            '腐蚀': 'erosion',
            'Dilation': 'dilation',
            '膨胀': 'dilation',
            'Opening': 'opening',
            '开运算': 'opening',
            'Closing': 'closing',
            '闭运算': 'closing',

            # Adjustments
            'Brightness': 'brightness',
            '亮度': 'brightness',
            'Threshold': 'threshold',
            '阈值': 'threshold',
            'Rotate': 'rotate',
            '旋转': 'rotate',
            'Flip': 'flip',
            '翻转': 'flip',
            'Resize': 'resize',
            '调整大小': 'resize',
            'Add Noise': 'noise',
            '添加噪声': 'noise',

            # Advanced
            'BG Blur': 'bg_blur',
            '背景模糊': 'bg_blur',

            # OCR/Text Processing
            'OCR Denoise': 'ocr_denoise',
            'OCR降噪': 'ocr_denoise',
            'OCR Binarize': 'ocr_binarize',
            'OCR二值化': 'ocr_binarize',
            'Text Detection': 'text_detect',
            '文本检测': 'text_detect',
            'Deskew': 'deskew',
            '纠偏': 'deskew',
            'OCR Recognize': 'ocr_recognize',
            'OCR识别': 'ocr_recognize',
            'Character Recognition': 'char_recognize',
            '字符识别': 'char_recognize',
            'Table Recognition': 'table_recognize',
            '表格识别': 'table_recognize',

            # Load
            'Load': 'load',
            '加载': 'load',
            'Open Image': 'load',
            '打开图片': 'load',
        }

        code_lines = []

        # Header comment
        code_lines.append(f'"""')
        code_lines.append(f'Image Processing Pipeline - Generated from History')
        code_lines.append(f'Export Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        code_lines.append(f'Total Steps: {len(path)}')
        code_lines.append(f'"""')
        code_lines.append('')

        # Imports
        code_lines.append('import sys')
        code_lines.append('import os')
        code_lines.append('import cv2')
        code_lines.append('import numpy as np')
        code_lines.append('from typing import Tuple')
        code_lines.append('')

        # Helper functions
        code_lines.append('# ========== Helper Functions ==========')
        code_lines.append('')

        # Add helper functions based on needed operations
        needed_helpers = set()
        for node in path:
            op_name = node.operation_name
            mapped = OPERATION_MAP.get(op_name)
            if mapped in ['sepia', 'cartoon', 'sharpen', 'emboss', 'hist_eq',
                         'gaussian_blur', 'median', 'bilateral', 'noise',
                         'canny', 'sobel', 'laplacian', 'scharr',
                         'erosion', 'dilation', 'opening', 'closing',
                         'bg_blur', 'ocr_denoise', 'ocr_binarize', 'text_detect',
                         'deskew', 'brightness', 'threshold', 'table_recognize']:
                needed_helpers.add(mapped)

        # Sepia
        if 'sepia' in needed_helpers:
            code_lines.append('def apply_sepia(image: np.ndarray) -> np.ndarray:')
            code_lines.append('    """Apply sepia tone effect."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        if len(image.shape) < 3:')
            code_lines.append('            raise ValueError("Sepia requires color image")')
            code_lines.append('        kernel = np.array([[0.272, 0.534, 0.131],')
            code_lines.append('                         [0.349, 0.686, 0.168],')
            code_lines.append('                         [0.393, 0.769, 0.189]])')
            code_lines.append('        result = cv2.transform(image, kernel)')
            code_lines.append('        result = np.clip(result, 0, 255).astype(np.uint8)')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"Sepia effect failed: {e}") from e')
            code_lines.append('')

        # Cartoon
        if 'cartoon' in needed_helpers:
            code_lines.append('def apply_cartoon(image: np.ndarray) -> np.ndarray:')
            code_lines.append('    """Apply cartoon effect."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        if len(image.shape) < 3:')
            code_lines.append('            raise ValueError("Cartoon effect requires color image")')
            code_lines.append('        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)')
            code_lines.append('        gray = cv2.medianBlur(gray, 5)')
            code_lines.append('        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,')
            code_lines.append('                                      cv2.THRESH_BINARY, 9, 9)')
            code_lines.append('        color = cv2.bilateralFilter(image, 9, 75, 75)')
            code_lines.append('        result = cv2.bitwise_and(color, color, mask=edges)')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"Cartoon effect failed: {e}") from e')
            code_lines.append('')

        # Sharpen
        if 'sharpen' in needed_helpers:
            code_lines.append('def apply_sharpen(image: np.ndarray) -> np.ndarray:')
            code_lines.append('    """Apply sharpening filter."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        kernel = np.array([[0, -1, 0],')
            code_lines.append('                         [-1, 5, -1],')
            code_lines.append('                         [0, -1, 0]])')
            code_lines.append('        result = cv2.filter2D(image, -1, kernel)')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"Sharpen filter failed: {e}") from e')
            code_lines.append('')

        # Emboss
        if 'emboss' in needed_helpers:
            code_lines.append('def apply_emboss(image: np.ndarray) -> np.ndarray:')
            code_lines.append('    """Apply emboss effect."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        kernel = np.array([[-2, -1, 0],')
            code_lines.append('                         [-1, 1, 1],')
            code_lines.append('                         [0, 1, 2]])')
            code_lines.append('        result = cv2.filter2D(image, -1, kernel)')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"Emboss effect failed: {e}") from e')
            code_lines.append('')

        # Histogram Equalization
        if 'hist_eq' in needed_helpers:
            code_lines.append('def apply_histogram_equalization(image: np.ndarray) -> np.ndarray:')
            code_lines.append('    """Apply histogram equalization."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        if len(image.shape) == 3:')
            code_lines.append('            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)')
            code_lines.append('            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])')
            code_lines.append('            result = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)')
            code_lines.append('        else:')
            code_lines.append('            result = cv2.equalizeHist(image)')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"Histogram equalization failed: {e}") from e')
            code_lines.append('')

        # Background Blur
        if 'bg_blur' in needed_helpers:
            code_lines.append('def apply_bg_blur(image: np.ndarray, blur_strength: int = 21) -> np.ndarray:')
            code_lines.append('    """Blur background keeping subject in focus."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        if len(image.shape) < 3:')
            code_lines.append('            raise ValueError("Background blur requires color image")')
            code_lines.append('        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)')
            code_lines.append('        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)')
            code_lines.append('        mask = cv2.GaussianBlur(mask, (5, 5), 0)')
            code_lines.append('        mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]')
            code_lines.append('        blurred = cv2.GaussianBlur(image, (blur_strength, blur_strength), 0)')
            code_lines.append('        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)')
            code_lines.append('        mask_norm = mask_3ch.astype(float) / 255.0')
            code_lines.append('        result = (image.astype(float) * mask_norm + blurred.astype(float) * (1 - mask_norm)).astype(np.uint8)')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"Background blur failed: {e}") from e')
            code_lines.append('')

        # OCR Denoise
        if 'ocr_denoise' in needed_helpers:
            code_lines.append('def denoise_for_ocr(image: np.ndarray, strength: int = 10) -> np.ndarray:')
            code_lines.append('    """Denoise image for OCR."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        if len(image.shape) == 3:')
            code_lines.append('            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)')
            code_lines.append('        else:')
            code_lines.append('            gray = image')
            code_lines.append('        result = cv2.fastNlMeansDenoising(gray, None, strength, 7, 21)')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"OCR denoising failed: {e}") from e')
            code_lines.append('')

        # OCR Binarize
        if 'ocr_binarize' in needed_helpers:
            code_lines.append('def binarize_for_ocr(image: np.ndarray, method: str = "otsu") -> np.ndarray:')
            code_lines.append('    """Binarize image for OCR."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        if len(image.shape) == 3:')
            code_lines.append('            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)')
            code_lines.append('        else:')
            code_lines.append('            gray = image')
            code_lines.append('        if method == "otsu":')
            code_lines.append('            _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)')
            code_lines.append('        else:')
            code_lines.append('            result = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,')
            code_lines.append('                                           cv2.THRESH_BINARY, 11, 2)')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"OCR binarization failed: {e}") from e')
            code_lines.append('')

        # Deskew
        if 'deskew' in needed_helpers:
            code_lines.append('def deskew_text(image: np.ndarray) -> np.ndarray:')
            code_lines.append('    """Deskew text image."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        if len(image.shape) == 3:')
            code_lines.append('            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)')
            code_lines.append('        else:')
            code_lines.append('            gray = image')
            code_lines.append('        coords = np.column_stack(np.where(gray > 0))')
            code_lines.append('        if len(coords) == 0:')
            code_lines.append('            raise ValueError("No text content found for deskewing")')
            code_lines.append('        angle = cv2.minAreaRect(coords)[-1]')
            code_lines.append('        if angle < -45:')
            code_lines.append('            angle = -(90 + angle)')
            code_lines.append('        else:')
            code_lines.append('            angle = -angle')
            code_lines.append('        (h, w) = image.shape[:2]')
            code_lines.append('        center = (w // 2, h // 2)')
            code_lines.append('        M = cv2.getRotationMatrix2D(center, angle, 1.0)')
            code_lines.append('        result = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC,')
            code_lines.append('                              borderMode=cv2.BORDER_REPLICATE)')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"Deskew operation failed: {e}") from e')
            code_lines.append('')

        # Table Recognition
        if 'table_recognize' in needed_helpers:
            code_lines.append('def detect_table_grid(image: np.ndarray, v_peak_threshold: float = 80.0,')
            code_lines.append('                      h_peak_threshold: float = 80.0) -> np.ndarray:')
            code_lines.append('    """Detect table grid lines using projections."""')
            code_lines.append('    try:')
            code_lines.append('        if image is None:')
            code_lines.append('            raise ValueError("Input image is None")')
            code_lines.append('        if len(image.shape) == 3:')
            code_lines.append('            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)')
            code_lines.append('        else:')
            code_lines.append('            gray = image.copy()')
            code_lines.append('       ')
            code_lines.append('        # Binarize image')
            code_lines.append('        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)')
            code_lines.append('        h, w = binary.shape[:2]')
            code_lines.append('        ')
            code_lines.append('        # Horizontal projection for detecting rows')
            code_lines.append('        h_proj = np.sum(binary, axis=1)')
            code_lines.append('        max_h = np.max(h_proj) if np.max(h_proj) > 0 else 1')
            code_lines.append('        h_threshold = max_h * (h_peak_threshold / 100.0)')
            code_lines.append('        ')
            code_lines.append('        # Find horizontal lines')
            code_lines.append('        h_lines = []')
            code_lines.append('        in_line = False')
            code_lines.append('        start_idx = 0')
            code_lines.append('        for i, val in enumerate(h_proj):')
            code_lines.append('            if val >= h_threshold and not in_line:')
            code_lines.append('                in_line = True')
            code_lines.append('                start_idx = i')
            code_lines.append('            elif val < h_threshold and in_line:')
            code_lines.append('                in_line = False')
            code_lines.append('                if i - start_idx >= 2:')
            code_lines.append('                    h_lines.append((start_idx, i))')
            code_lines.append('        ')
            code_lines.append('        # Vertical projection for detecting columns')
            code_lines.append('        v_proj = np.sum(binary, axis=0)')
            code_lines.append('        max_v = np.max(v_proj) if np.max(v_proj) > 0 else 1')
            code_lines.append('        v_threshold = max_v * (v_peak_threshold / 100.0)')
            code_lines.append('        ')
            code_lines.append('        # Find vertical lines')
            code_lines.append('        v_lines = []')
            code_lines.append('        in_line = False')
            code_lines.append('        start_idx = 0')
            code_lines.append('        for i, val in enumerate(v_proj):')
            code_lines.append('            if val >= v_threshold and not in_line:')
            code_lines.append('                in_line = True')
            code_lines.append('                start_idx = i')
            code_lines.append('            elif val < v_threshold and in_line:')
            code_lines.append('                in_line = False')
            code_lines.append('                if i - start_idx >= 2:')
            code_lines.append('                    v_lines.append((start_idx, i))')
            code_lines.append('        ')
            code_lines.append('        # Create visualization')
            code_lines.append('        result = image.copy()')
            code_lines.append('        if len(result.shape) == 2:')
            code_lines.append('            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)')
            code_lines.append('        ')
            code_lines.append('        # Draw horizontal lines')
            code_lines.append('        for start, end in h_lines:')
            code_lines.append('            y = (start + end) // 2')
            code_lines.append('            cv2.line(result, (0, y), (w, y), (0, 0, 255), 2)')
            code_lines.append('        ')
            code_lines.append('        # Draw vertical lines')
            code_lines.append('        for start, end in v_lines:')
            code_lines.append('            x = (start + end) // 2')
            code_lines.append('            cv2.line(result, (x, 0), (x, h), (0, 165, 255), 2)')
            code_lines.append('        ')
            code_lines.append('        print(f"  Detected {len(h_lines)} horizontal lines, {len(v_lines)} vertical lines")')
            code_lines.append('        return result')
            code_lines.append('    except Exception as e:')
            code_lines.append('        raise RuntimeError(f"Table recognition failed: {e}") from e')
            code_lines.append('')

        code_lines.append('')

        # Main processing function
        code_lines.append('# ========== Main Processing Pipeline ==========')
        code_lines.append('')
        code_lines.append('def process_image(image_path: str, output_path: str = None) -> np.ndarray:')
        code_lines.append('    """')
        code_lines.append('    Process image through the defined pipeline.')
        code_lines.append('    ')
        code_lines.append('    Args:')
        code_lines.append('        image_path: Path to input image')
        code_lines.append('        output_path: Optional path to save result')
        code_lines.append('    ')
        code_lines.append('    Returns:')
        code_lines.append('        Processed image as numpy array')
        code_lines.append('    """')
        code_lines.append('    # Load image')
        code_lines.append('    image = cv2.imread(image_path)')
        code_lines.append('    if image is None:')
        code_lines.append('        raise ValueError(f"Could not load image: {image_path}")')
        code_lines.append('    ')
        code_lines.append('    print(f"Loaded image: {image.shape}")')
        code_lines.append('    ')

        # Processing steps with exception handling
        step_num = 1
        for node in path:
            op_name = node.operation_name
            code_lines.append(f'    # Step {step_num}: {op_name}')
            code_lines.append(f'    try:')

            # Get operation code
            mapped = OPERATION_MAP.get(op_name, op_name)

            if mapped and mapped.startswith('cv2.COLOR'):
                # Color space conversion
                code_lines.append(f'        image = cv2.cvtColor(image, {mapped})')
                code_lines.append(f'        print(f"  Step {step_num}: {op_name} -> {{image.shape}}")')
            elif mapped == 'cv2.bitwise_not(image)':
                # Invert
                code_lines.append('        image = cv2.bitwise_not(image)')
                code_lines.append(f'        print(f"  Step {step_num}: {op_name}")')
            elif mapped in ['sepia', 'cartoon', 'sharpen', 'emboss', 'hist_eq',
                           'bg_blur', 'ocr_denoise', 'ocr_binarize', 'deskew']:
                # Helper functions
                func_name = f'apply_{mapped}'
                code_lines.append(f'        image = {func_name}(image)')
                code_lines.append(f'        print(f"  Step {step_num}: {op_name}")')
            elif mapped == 'gaussian_blur':
                code_lines.append('        image = cv2.GaussianBlur(image, (5, 5), 0)')
                code_lines.append(f'        print(f"  Step {step_num}: Gaussian Blur")')
            elif mapped == 'median':
                code_lines.append('        image = cv2.medianBlur(image, 5)')
                code_lines.append(f'        print(f"  Step {step_num}: Median Filter")')
            elif mapped == 'bilateral':
                code_lines.append('        image = cv2.bilateralFilter(image, 9, 75, 75)')
                code_lines.append(f'        print(f"  Step {step_num}: Bilateral Filter")')
            elif mapped == 'canny':
                code_lines.append('        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image')
                code_lines.append('        image = cv2.Canny(gray, 100, 200)')
                code_lines.append(f'        print(f"  Step {step_num}: Canny Edge Detection")')
            elif mapped == 'sobel':
                code_lines.append('        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image')
                code_lines.append('        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)')
                code_lines.append('        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)')
                code_lines.append('        image = cv2.convertScaleAbs(cv2.magnitude(sobelx, sobely))')
                code_lines.append(f'        print(f"  Step {step_num}: Sobel Edge Detection")')
            elif mapped == 'laplacian':
                code_lines.append('        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image')
                code_lines.append('        lap = cv2.Laplacian(gray, cv2.CV_64F)')
                code_lines.append('        image = cv2.convertScaleAbs(lap)')
                code_lines.append(f'        print(f"  Step {step_num}: Laplacian Edge Detection")')
            elif mapped == 'scharr':
                code_lines.append('        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image')
                code_lines.append('        scharrx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)')
                code_lines.append('        scharry = cv2.Scharr(gray, cv2.CV_64F, 0, 1)')
                code_lines.append('        image = cv2.convertScaleAbs(cv2.magnitude(scharrx, scharry))')
                code_lines.append(f'        print(f"  Step {step_num}: Scharr Edge Detection")')
            elif mapped in ['erosion', 'dilation', 'opening', 'closing']:
                kernel_size = 5
                if mapped == 'erosion':
                    code_lines.append(f'        kernel = np.ones(({kernel_size}, {kernel_size}), np.uint8)')
                    code_lines.append('        image = cv2.erode(image, kernel, iterations=1)')
                elif mapped == 'dilation':
                    code_lines.append(f'        kernel = np.ones(({kernel_size}, {kernel_size}), np.uint8)')
                    code_lines.append('        image = cv2.dilate(image, kernel, iterations=1)')
                elif mapped == 'opening':
                    code_lines.append(f'        kernel = np.ones(({kernel_size}, {kernel_size}), np.uint8)')
                    code_lines.append('        image = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)')
                elif mapped == 'closing':
                    code_lines.append(f'        kernel = np.ones(({kernel_size}, {kernel_size}), np.uint8)')
                    code_lines.append('        image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)')
                code_lines.append(f'        print(f"  Step {step_num}: {op_name}")')
            elif mapped == 'brightness':
                code_lines.append('        alpha = 1.0  # Contrast')
                code_lines.append('        beta = 30    # Brightness')
                code_lines.append('        image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)')
                code_lines.append(f'        print(f"  Step {step_num}: Brightness/Contrast Adjustment")')
            elif mapped == 'threshold':
                code_lines.append('        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image')
                code_lines.append('        _, image = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)')
                code_lines.append(f'        print(f"  Step {step_num}: Threshold")')
            elif mapped == 'rotate':
                code_lines.append('        (h, w) = image.shape[:2]')
                code_lines.append('        center = (w // 2, h // 2)')
                code_lines.append('        M = cv2.getRotationMatrix2D(center, 90, 1.0)')
                code_lines.append('        image = cv2.warpAffine(image, M, (w, h))')
                code_lines.append(f'        print(f"  Step {step_num}: Rotate 90 degrees")')
            elif mapped == 'flip':
                code_lines.append('        image = cv2.flip(image, 1)  # 1 = horizontal flip')
                code_lines.append(f'        print(f"  Step {step_num}: Horizontal Flip")')
            elif mapped == 'resize':
                code_lines.append('        image = cv2.resize(image, (640, 480))  # Adjust size as needed')
                code_lines.append(f'        print(f"  Step {step_num}: Resize -> {{image.shape}}")')
            elif mapped == 'noise':
                code_lines.append('        noise = np.random.normal(0, 25, image.shape).astype(np.uint8)')
                code_lines.append('        image = cv2.add(image, noise)')
                code_lines.append(f'        print(f"  Step {step_num}: Add Gaussian Noise")')
            elif mapped == 'table_recognize':
                code_lines.append('        image = detect_table_grid(image, v_peak_threshold=80.0, h_peak_threshold=80.0)')
                code_lines.append(f'        print(f"  Step {step_num}: Table Recognition")')
            else:
                # Unknown operation - add comment
                code_lines.append(f'        # TODO: Implement {op_name}')
                code_lines.append(f'        print(f"  Step {step_num}: {op_name} (skipping)")')

            code_lines.append(f'    except Exception as e:')
            code_lines.append(f'        raise RuntimeError(f"Step {step_num} ({op_name}) failed: {{e}}") from e')
            code_lines.append('    ')
            step_num += 1

        # Save result
        code_lines.append('    # Save result')
        code_lines.append('    if output_path:')
        code_lines.append('        cv2.imwrite(output_path, image)')
        code_lines.append('        print(f"Saved result to: {output_path}")')
        code_lines.append('    ')
        code_lines.append('    return image')
        code_lines.append('')

        # Test code
        code_lines.append('# ========== Test Code ==========')
        code_lines.append('')
        code_lines.append('if __name__ == "__main__":')
        code_lines.append('    # Check command line arguments')
        code_lines.append('    if len(sys.argv) < 2:')
        code_lines.append('        print("Usage: python process_image.py <input_image_path> [output_image_path]")')
        code_lines.append('        print("Example: python process_image.py input.jpg output.jpg")')
        code_lines.append('        sys.exit(1)')
        code_lines.append('    ')
        code_lines.append('    input_path = sys.argv[1]')
        code_lines.append('    output_path = sys.argv[2] if len(sys.argv) > 2 else "output_result.jpg"')
        code_lines.append('    ')
        code_lines.append('    try:')
        code_lines.append('        result = process_image(input_path, output_path)')
        code_lines.append('        print("\\nProcessing complete!")')
        code_lines.append('        print(f"Final image shape: {result.shape}")')
        code_lines.append('        ')
        code_lines.append('        # Display result (optional - requires matplotlib)')
        code_lines.append('        try:')
        code_lines.append('            import matplotlib.pyplot as plt')
        code_lines.append('            if len(result.shape) == 3 and result.shape[2] == 3:')
        code_lines.append('                display_img = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)')
        code_lines.append('            else:')
        code_lines.append('                display_img = result')
        code_lines.append('            plt.figure(figsize=(10, 8))')
        code_lines.append('            plt.imshow(display_img, cmap="gray" if len(result.shape) == 2 else None)')
        code_lines.append('            plt.title("Processed Image")')
        code_lines.append('            plt.axis("off")')
        code_lines.append('            plt.tight_layout()')
        code_lines.append('            plt.show()')
        code_lines.append('        except ImportError:')
        code_lines.append('            print("Note: Install matplotlib to display the result image")')
        code_lines.append('            pass')
        code_lines.append('            ')
        code_lines.append('    except Exception as e:')
        code_lines.append('        print(f"Error: {e}")')
        code_lines.append('        sys.exit(1)')
        code_lines.append('')

        return '\n'.join(code_lines)
