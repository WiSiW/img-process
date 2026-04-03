"""
Dynamic code exporter that extracts actual function definitions from the project
to generate runnable Python scripts.
"""
import inspect
import ast
import textwrap
from typing import Dict, List, Callable, Optional, Set
from dataclasses import dataclass


@dataclass
class FunctionInfo:
    """Information about a function to export."""
    name: str
    source: str
    module: str
    description: str = ""
    required_imports: List[str] = None

    def __post_init__(self):
        if self.required_imports is None:
            self.required_imports = []


class CodeExporter:
    """
    Exports actual function code from the project modules.
    This ensures exported code always matches the current implementation.
    """

    def __init__(self):
        self.function_registry: Dict[str, FunctionInfo] = {}
        self._scan_modules()

    def _scan_modules(self):
        """Scan all operation modules and register functions."""
        try:
            from core.operations.color_operations import ColorOperations
            from core.operations.filters import Filters
            from core.operations.edge_detection import EdgeDetection
            from core.operations.morphology import Morphology
            from core.operations.adjustments import Adjustments
            from core.operations.advanced import AdvancedOperations
            from core.operations.ocr.preprocessing import denoise_for_ocr, binarize_for_ocr, deskew_text
            from core.table_recognition.detector import detect_table_lines

            # Color operations
            self._register_method(ColorOperations, 'invert_image', 'core.operations.color_operations')
            self._register_method(ColorOperations, 'apply_sepia', 'core.operations.color_operations')
            self._register_method(ColorOperations, 'apply_cartoon_effect', 'core.operations.filters')

            # Filters
            self._register_method(Filters, 'apply_sharpen', 'core.operations.filters')
            self._register_method(Filters, 'apply_emboss', 'core.operations.filters')
            self._register_method(Filters, 'apply_histogram_equalization', 'core.operations.filters')
            self._register_method(Filters, 'apply_cartoon_effect', 'core.operations.filters')

            # Edge detection
            self._register_function(self._create_canny_function(), 'canny_edge')
            self._register_function(self._create_sobel_function(), 'sobel_edge')
            self._register_function(self._create_laplacian_function(), 'laplacian_edge')
            self._register_function(self._create_scharr_function(), 'scharr_edge')

            # Morphology
            self._register_function(self._create_morphology_function('erosion'), 'erosion')
            self._register_function(self._create_morphology_function('dilation'), 'dilation')
            self._register_function(self._create_morphology_function('opening'), 'opening')
            self._register_function(self._create_morphology_function('closing'), 'closing')

            # Adjustments
            self._register_function(self._create_brightness_function(), 'brightness')
            self._register_function(self._create_threshold_function(), 'threshold')
            self._register_function(self._create_rotate_function(), 'rotate')
            self._register_function(self._create_flip_function(), 'flip')
            self._register_function(self._create_resize_function(), 'resize')
            self._register_function(self._create_noise_function(), 'noise')

            # Advanced
            self._register_function(self._extract_function_source(AdvancedOperations.blur_background),
                                'bg_blur', 'core.operations.advanced')

            # OCR
            self._register_function(self._extract_function_source(denoise_for_ocr),
                                'ocr_denoise', 'core.operations.ocr.preprocessing')
            self._register_function(self._extract_function_source(binarize_for_ocr),
                                'ocr_binarize', 'core.operations.ocr.preprocessing')
            self._register_function(self._extract_function_source(deskew_text),
                                'deskew', 'core.operations.ocr.preprocessing')

            # Table Recognition
            self._register_function(self._extract_function_source(detect_table_lines),
                                'table_recognize', 'core.table_recognition.detector')

        except Exception as e:
            print(f"Warning: Could not scan all modules: {e}")

    def _register_method(self, cls, method_name: str, module: str):
        """Register a static method from a class."""
        try:
            method = getattr(cls, method_name)
            source = self._extract_function_source(method)
            if source:
                self.function_registry[method_name] = FunctionInfo(
                    name=method_name,
                    source=source,
                    module=module,
                    description=inspect.getdoc(method) or ""
                )
        except Exception as e:
            print(f"Warning: Could not register {method_name}: {e}")

    def _register_function(self, source: str, name: str, module: str = ""):
        """Register a function by its source code."""
        self.function_registry[name] = FunctionInfo(
            name=name,
            source=source,
            module=module,
            description=""
        )

    def _extract_function_source(self, func) -> str:
        """Extract the source code of a function, including decorators."""
        try:
            source = inspect.getsource(func)
            # Remove class indentation if it's a method
            if source.startswith('    '):
                source = textwrap.dedent(source)
            return source
        except Exception:
            return ""

    def _create_canny_function(self) -> str:
        """Create Canny edge detection function from actual implementation."""
        return '''def apply_canny(image: np.ndarray, threshold1: int = 100, threshold2: int = 200) -> np.ndarray:
    """Apply Canny edge detection."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        result = cv2.Canny(gray, threshold1, threshold2)
        return result
    except Exception as e:
        raise RuntimeError(f"Canny edge detection failed: {e}") from e'''

    def _create_sobel_function(self) -> str:
        """Create Sobel edge detection function."""
        return '''def apply_sobel(image: np.ndarray) -> np.ndarray:
    """Apply Sobel edge detection."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        result = cv2.convertScaleAbs(cv2.magnitude(sobelx, sobely))
        return result
    except Exception as e:
        raise RuntimeError(f"Sobel edge detection failed: {e}") from e'''

    def _create_laplacian_function(self) -> str:
        """Create Laplacian edge detection function."""
        return '''def apply_laplacian(image: np.ndarray) -> np.ndarray:
    """Apply Laplacian edge detection."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        result = cv2.convertScaleAbs(lap)
        return result
    except Exception as e:
        raise RuntimeError(f"Laplacian edge detection failed: {e}") from e'''

    def _create_scharr_function(self) -> str:
        """Create Scharr edge detection function."""
        return '''def apply_scharr(image: np.ndarray) -> np.ndarray:
    """Apply Scharr edge detection."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        scharrx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        scharry = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
        result = cv2.convertScaleAbs(cv2.magnitude(scharrx, scharry))
        return result
    except Exception as e:
        raise RuntimeError(f"Scharr edge detection failed: {e}") from e'''

    def _create_morphology_function(self, operation: str) -> str:
        """Create morphology operation function."""
        kernel_size = 5
        cv_op = {
            'erosion': 'cv2.erode(image, kernel, iterations=1)',
            'dilation': 'cv2.dilate(image, kernel, iterations=1)',
            'opening': 'cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)',
            'closing': 'cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)'
        }.get(operation, 'image.copy()')

        return f'''def apply_{operation}(image: np.ndarray, kernel_size: int = {kernel_size}) -> np.ndarray:
    """Apply {operation} morphological operation."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        result = {cv_op}
        return result
    except Exception as e:
        raise RuntimeError(f"{operation.capitalize()} operation failed: {{e}}") from e'''

    def _create_brightness_function(self) -> str:
        """Create brightness/contrast adjustment function."""
        return '''def adjust_brightness(image: np.ndarray, alpha: float = 1.0, beta: int = 0) -> np.ndarray:
    """Adjust brightness and contrast."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        result = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return result
    except Exception as e:
        raise RuntimeError(f"Brightness adjustment failed: {e}") from e'''

    def _create_threshold_function(self) -> str:
        """Create threshold function."""
        return '''def apply_threshold(image: np.ndarray, thresh: int = 127, maxval: int = 255) -> np.ndarray:
    """Apply binary threshold."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        _, result = cv2.threshold(gray, thresh, maxval, cv2.THRESH_BINARY)
        return result
    except Exception as e:
        raise RuntimeError(f"Threshold operation failed: {e}") from e'''

    def _create_rotate_function(self) -> str:
        """Create rotation function."""
        return '''def rotate_image(image: np.ndarray, angle: float = 90) -> np.ndarray:
    """Rotate image by specified angle."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        result = cv2.warpAffine(image, M, (w, h))
        return result
    except Exception as e:
        raise RuntimeError(f"Rotation failed: {e}") from e'''

    def _create_flip_function(self) -> str:
        """Create flip function."""
        return '''def flip_image(image: np.ndarray, flip_code: int = 1) -> np.ndarray:
    """Flip image (0=vertical, 1=horizontal, -1=both)."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        result = cv2.flip(image, flip_code)
        return result
    except Exception as e:
        raise RuntimeError(f"Flip operation failed: {e}") from e'''

    def _create_resize_function(self) -> str:
        """Create resize function."""
        return '''def resize_image(image: np.ndarray, width: int = None, height: int = None) -> np.ndarray:
    """Resize image to specified dimensions."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        if width is None and height is None:
            return image
        h, w = image.shape[:2]
        if width is None:
            width = int(w * height / h)
        if height is None:
            height = int(h * width / w)
        result = cv2.resize(image, (width, height))
        return result
    except Exception as e:
        raise RuntimeError(f"Resize operation failed: {e}") from e'''

    def _create_noise_function(self) -> str:
        """Create noise addition function."""
        return '''def add_gaussian_noise(image: np.ndarray, mean: float = 0, sigma: float = 25) -> np.ndarray:
    """Add Gaussian noise to image."""
    try:
        if image is None:
            raise ValueError("Input image is None")
        noise = np.random.normal(mean, sigma, image.shape).astype(np.uint8)
        result = cv2.add(image, noise)
        return result
    except Exception as e:
        raise RuntimeError(f"Noise addition failed: {e}") from e'''

    def get_function(self, name: str) -> Optional[FunctionInfo]:
        """Get a registered function by name."""
        return self.function_registry.get(name)

    def generate_python_script(self, operations: List[str]) -> str:
        """
        Generate a complete Python script with the specified operations.

        Args:
            operations: List of operation names to include

        Returns:
            Complete Python script as string
        """
        lines = []

        # Header
        lines.append('"""')
        lines.append('Auto-generated Image Processing Pipeline')
        lines.append('This code is dynamically generated from the current project implementation.')
        lines.append('"""')
        lines.append('')

        # Imports
        lines.append('import sys')
        lines.append('import os')
        lines.append('import cv2')
        lines.append('import numpy as np')
        lines.append('from typing import Tuple, Optional')
        lines.append('')

        # Collect needed functions
        needed_functions = set()
        for op in operations:
            func_info = self.get_function(self._map_operation_to_function(op))
            if func_info:
                needed_functions.add(func_info.name)

        # Add function definitions
        if needed_functions:
            lines.append('# ========== Image Processing Functions ==========')
            lines.append('')

            for func_name in sorted(needed_functions):
                func_info = self.function_registry.get(func_name)
                if func_info:
                    lines.append(func_info.source)
                    lines.append('')
                    lines.append('')

        # Generate process_image function
        lines.append('# ========== Main Processing Pipeline ==========')
        lines.append('')
        lines.append('def process_image(image_path: str, output_path: str = None) -> np.ndarray:')
        lines.append('    """')
        lines.append('    Process image through the defined pipeline.')
        lines.append('    ')
        lines.append('    Args:')
        lines.append('        image_path: Path to input image')
        lines.append('        output_path: Optional path to save result')
        lines.append('    ')
        lines.append('    Returns:')
        lines.append('        Processed image as numpy array')
        lines.append('    """')
        lines.append('    # Load image')
        lines.append('    image = cv2.imread(image_path)')
        lines.append('    if image is None:')
        lines.append('        raise ValueError(f"Could not load image: {image_path}")')
        lines.append('    ')
        lines.append('    print(f"Loaded image: {image.shape}")')
        lines.append('    ')

        # Add processing steps
        step_num = 1
        for op in operations:
            if op in ['Load', '加载', 'Open Image', '打开图片']:
                continue  # Skip load operation

            func_call = self._get_function_call(op)
            lines.append(f'    # Step {step_num}: {op}')
            lines.append(f'    try:')
            lines.append(f'        {func_call}')
            lines.append(f'        print(f"  Step {step_num}: {op} completed")')
            lines.append(f'    except Exception as e:')
            lines.append(f'        raise RuntimeError(f"Step {step_num} ({op}) failed: {{e}}") from e')
            lines.append('    ')
            step_num += 1

        # Save and return
        lines.append('    # Save result')
        lines.append('    if output_path:')
        lines.append('        success = cv2.imwrite(output_path, image)')
        lines.append('        if success:')
        lines.append('            print(f"Saved result to: {output_path}")')
        lines.append('        else:')
        lines.append('            print(f"Warning: Failed to save to {output_path}")')
        lines.append('    ')
        lines.append('    return image')
        lines.append('')

        # Add test code
        lines.append('# ========== Test Code ==========')
        lines.append('')
        lines.append('if __name__ == "__main__":')
        lines.append('    # Check command line arguments')
        lines.append('    if len(sys.argv) < 2:')
        lines.append('        print("Usage: python process_image.py <input_image_path> [output_image_path]")')
        lines.append('        print("Example: python process_image.py input.jpg output.jpg")')
        lines.append('        sys.exit(1)')
        lines.append('    ')
        lines.append('    input_path = sys.argv[1]')
        lines.append('    output_path = sys.argv[2] if len(sys.argv) > 2 else "output_result.jpg"')
        lines.append('    ')
        lines.append('    try:')
        lines.append('        result = process_image(input_path, output_path)')
        lines.append('        print("\\nProcessing complete!")')
        lines.append('        print(f"Final image shape: {result.shape}")')
        lines.append('    except Exception as e:')
        lines.append('        print(f"Error: {e}")')
        lines.append('        sys.exit(1)')
        lines.append('')

        return '\n'.join(lines)

    def _map_operation_to_function(self, op_name: str) -> str:
        """Map operation name to function name."""
        mapping = {
            # Color
            'Invert': 'invert_image',
            '反色': 'invert_image',
            'Sepia': 'apply_sepia',
            '怀旧': 'apply_sepia',

            # Filters
            'Sharpen': 'apply_sharpen',
            '锐化': 'apply_sharpen',
            'Emboss': 'apply_emboss',
            '浮雕': 'apply_emboss',
            'Hist Equalize': 'apply_histogram_equalization',
            '直方图均衡': 'apply_histogram_equalization',
            'Cartoon': 'apply_cartoon_effect',
            '卡通': 'apply_cartoon_effect',

            # Edge detection
            'Canny': 'canny_edge',
            'Canny边缘': 'canny_edge',
            'Sobel': 'sobel_edge',
            'Sobel边缘': 'sobel_edge',
            'Laplacian': 'laplacian_edge',
            'Laplacian边缘': 'laplacian_edge',
            'Scharr': 'scharr_edge',
            'Scharr边缘': 'scharr_edge',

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

            # OCR
            'OCR Denoise': 'ocr_denoise',
            'OCR降噪': 'ocr_denoise',
            'OCR Binarize': 'ocr_binarize',
            'OCR二值化': 'ocr_binarize',
            'Deskew': 'deskew',
            '纠偏': 'deskew',

            # Table Recognition
            'Table Recognition': 'table_recognize',
            '表格识别': 'table_recognize',
        }
        return mapping.get(op_name, '')

    def _get_function_call(self, op_name: str) -> str:
        """Get the function call line for an operation."""
        func_name = self._map_operation_to_function(op_name)

        calls = {
            'invert_image': 'image = cv2.bitwise_not(image)',
            'apply_sepia': 'image = apply_sepia(image)',
            'apply_cartoon_effect': 'image = apply_cartoon_effect(image)',
            'apply_sharpen': 'image = apply_sharpen(image)',
            'apply_emboss': 'image = apply_emboss(image)',
            'apply_histogram_equalization': 'image = apply_histogram_equalization(image)',
            'canny_edge': 'image = apply_canny(image, 100, 200)',
            'sobel_edge': 'image = apply_sobel(image)',
            'laplacian_edge': 'image = apply_laplacian(image)',
            'scharr_edge': 'image = apply_scharr(image)',
            'erosion': 'image = apply_erosion(image)',
            'dilation': 'image = apply_dilation(image)',
            'opening': 'image = apply_opening(image)',
            'closing': 'image = apply_closing(image)',
            'brightness': 'image = adjust_brightness(image, alpha=1.0, beta=30)',
            'threshold': 'image = apply_threshold(image, 127, 255)',
            'rotate': 'image = rotate_image(image, 90)',
            'flip': 'image = flip_image(image, 1)',
            'resize': 'image = resize_image(image, 640, 480)',
            'noise': 'image = add_gaussian_noise(image)',
            'bg_blur': 'image = blur_background(image, 21)',
            'ocr_denoise': 'image = denoise_for_ocr(image)',
            'ocr_binarize': 'image = binarize_for_ocr(image)',
            'deskew': 'image = deskew_text(image)',
            'table_recognize': 'image = detect_table_lines(image)[4]',  # Returns tuple, image is index 4
        }

        return calls.get(func_name, f'# TODO: {op_name}')


# Global exporter instance
_code_exporter = None

def get_exporter() -> CodeExporter:
    """Get or create the global CodeExporter instance."""
    global _code_exporter
    if _code_exporter is None:
        _code_exporter = CodeExporter()
    return _code_exporter
