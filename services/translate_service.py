import argostranslate.package
import argostranslate.translate

from utils.logger import logger
from utils.config import settings

_INSTALLED_LANGUAGES = {}

def _install_package_if_needed(from_code: str, to_code: str, available_packages: list, installed_codes: set):
    """A helper function to find and install a single language package if not already present."""
    if (from_code, to_code) in installed_codes:
        return

    package_to_install = next(
        filter(
            lambda x: x.from_code == from_code and x.to_code == to_code,
            available_packages
        ),
        None
    )
    if package_to_install:
        logger.info(f"Downloading and installing language package: {from_code} -> {to_code}")
        package_to_install.install()
    else:
        logger.warning(f"Could not find a translation package for '{from_code}' -> '{to_code}'.")


def startup_install_languages():
    """Dynamically installs Argos Translate language packages based on the config."""
    supported_codes = {code.strip() for code in settings.SUPPORTED_LANGUAGES.split(',')}
    if not supported_codes:
        logger.warning("No languages configured for translation service.")
        return

    logger.info(f"Installing translation models for: {list(supported_codes)}")
    try:
        argostranslate.package.update_package_index()
        available_packages = argostranslate.package.get_available_packages()
        installed_packages = argostranslate.package.get_installed_packages()
        installed_codes = {(p.from_code, p.to_code) for p in installed_packages}

        for code in supported_codes:
            if code == 'en': continue
            _install_package_if_needed('en', code, available_packages, installed_codes)
            _install_package_if_needed(code, 'en', available_packages, installed_codes)
        
        loaded_langs = argostranslate.translate.get_installed_languages()
        for lang in loaded_langs:
            if lang.code in supported_codes:
                _INSTALLED_LANGUAGES[lang.code] = lang
        
        logger.info(f"Translation models loaded for: {list(_INSTALLED_LANGUAGES.keys())}")

    except Exception as e:
        logger.error(f"FATAL: Error during language package installation: {e}", exc_info=True)

def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """Translates text between any two supported languages, using English as a bridge if necessary."""
    if not _INSTALLED_LANGUAGES:
        return "Error: Translation models are not loaded."
    if source_lang == target_lang:
        return text

    source_language = _INSTALLED_LANGUAGES.get(source_lang)
    target_language = _INSTALLED_LANGUAGES.get(target_lang)
    english_language = _INSTALLED_LANGUAGES.get('en')

    if not source_language or not target_language:
        unsupported = [code for code in [source_lang, target_lang] if code not in _INSTALLED_LANGUAGES]
        return f"Error: Translation failed. Unsupported language codes: {unsupported}"

    try:
        # --- FIX: Use the correct top-level argostranslate.translate.translate function ---
        if source_lang == 'en' or target_lang == 'en':
            logger.info(f"Performing direct translation: {source_lang} -> {target_lang}")
            return argostranslate.translate.translate(text, source_language, target_language)
        else:
            if not english_language: return "Error: English bridge language not available for two-hop translation."
            logger.info(f"Performing two-hop translation via English: {source_lang} -> en -> {target_lang}")
            # Step A: Translate from source language to English
            text_in_english = argostranslate.translate.translate(text, source_language, english_language)
            # Step B: Translate from English to target language
            return argostranslate.translate.translate(text_in_english, english_language, target_language)
            
    except Exception as e:
        logger.error(f"An error occurred during translation: {e}", exc_info=True)
        return "Error: Could not translate the text."