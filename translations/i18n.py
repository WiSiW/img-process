"""
Internationalization support for the image processor application.
Supports Chinese (zh_CN) and English (en_US).
"""
import json
import os
from typing import Dict, Optional


class Translator:
    """Simple translator class for application strings."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._current_lang = "zh_CN"  # Default language
        self._translations: Dict[str, Dict[str, str]] = {}
        self._load_translations()
        self._initialized = True

    def _load_translations(self):
        """Load all translation files."""
        translations_dir = os.path.dirname(os.path.abspath(__file__))

        for lang_file in ["zh_CN.json", "en_US.json"]:
            filepath = os.path.join(translations_dir, lang_file)
            if os.path.exists(filepath):
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        lang_code = lang_file.replace('.json', '')
                        self._translations[lang_code] = json.load(f)
                except Exception as e:
                    print(f"Error loading translation file {lang_file}: {e}")

    def set_language(self, lang_code: str):
        """Set the current language."""
        if lang_code in self._translations:
            self._current_lang = lang_code
            print(f"Language switched to: {lang_code}")

    def get_language(self) -> str:
        """Get the current language code."""
        return self._current_lang

    def get_available_languages(self) -> Dict[str, str]:
        """Get available languages with their display names.

        Use hardcoded display names to avoid translation issues.
        """
        return {
            "zh_CN": "中文 (Chinese)",
            "en_US": "English (英文)"
        }

    def _(self, text: str) -> str:
        """Translate a string."""
        translations = self._translations.get(self._current_lang, {})
        result = translations.get(text, text)
        return result

    def translate(self, text: str, **kwargs) -> str:
        """Translate and format a string."""
        translated = self._(text)
        if kwargs:
            translated = translated.format(**kwargs)
        return translated


# Global translator instance
translator = Translator()

# Convenience function
_ = translator._
t = translator.translate


def set_language(lang_code: str):
    """Set application language."""
    translator.set_language(lang_code)


def get_language() -> str:
    """Get current language code."""
    return translator.get_language()


def get_available_languages() -> Dict[str, str]:
    """Get available languages."""
    return translator.get_available_languages()
