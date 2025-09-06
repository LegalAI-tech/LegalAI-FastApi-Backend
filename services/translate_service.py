import argostranslate.package
import argostranslate.translate

from utils.logger import logger
from utils.config import settings

# This dictionary will be populated at application startup by the lifespan event in main.py.
_INSTALLED_LANGUAGES = {}

def _install_package(from_code: str, to_code: str, available_packages: list):
    """A helper function to find and install a single language package."""
    package_to_install = next(
        filter(
            lambda x: x.from_code == from_code and x.to_code == to_code,
            available_packages
        ),
        None
    )
    if package_to_install:
        if not package_to_install.is_installed():
            logger.info(f"Downloading and installing language package: {from_code} -> {to_code}")
            package_to_install.install()
    else:
        logger.warning(f"Could not find a translation package for '{from_code}' -> '{to_code}'.")


def startup_install_languages():
    """
    Dynamically installs Argos Translate language packages for bi-directional translation
    using English as a bridge, based on the languages listed in the config.
    """
    supported_codes = {code.strip() for code in settings.SUPPORTED_LANGUAGES.split(',')}
    if not supported_codes:
        logger.warning("No supported languages configured for translation service.")
        return

    logger.info(f"Installing translation models for: {list(supported_codes)}")
    try:
        argostranslate.package.update_package_index()
        available_packages = argostranslate.package.get_available_packages()
        
        for code in supported_codes:
            if code == 'en':
                continue
            # Install packages for both directions: to English and from English
            _install_package('en', code, available_packages) # For en -> X
            _install_package(code, 'en', available_packages) # For X -> en

        installed_languages = argostranslate.translate.get_installed_languages()
        for lang in installed_languages:
            if lang.code in supported_codes:
                _INSTALLED_LANGUAGES[lang.code] = lang
        
        logger.info(f"Translation models successfully loaded for: {list(_INSTALLED_LANGUAGES.keys())}")
        
    except Exception as e:
        logger.error(f"FATAL: An error occurred during language package installation: {e}")


def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """
    Translates text between any two supported languages, using English as a bridge if necessary.
    """
    if not _INSTALLED_LANGUAGES:
        return "Error: Translation models are not loaded."

    if source_lang == target_lang:
        return text

    source_language = _INSTALLED_LANGUAGES.get(source_lang)
    target_language = _INSTALLED_LANGUAGES.get(target_lang)
    english_language = _INSTALLED_LANGUAGES.get('en')

    if not source_language or not target_language or not english_language:
        unsupported = [code for code in [source_lang, target_lang] if code not in _INSTALLED_LANGUAGES]
        msg = f"Translation failed. Unsupported language codes: {unsupported}"
        logger.warning(msg)
        return f"Error: {msg}"

    try:
        # Case 1: Direct translation (source is English or target is English)
        if source_lang == 'en' or target_lang == 'en':
            logger.info(f"Performing direct translation: {source_lang} -> {target_lang}")
            return source_language.translate(text, target_language)
        
        # Case 2: Two-hop translation (neither source nor target is English)
        else:
            logger.info(f"Performing two-hop translation via English: {source_lang} -> en -> {target_lang}")
            # Step A: Translate from source language to English
            text_in_english = source_language.translate(text, english_language)
            # Step B: Translate from English to target language
            final_translation = english_language.translate(text_in_english, target_language)
            return final_translation

    except Exception as e:
        logger.error(f"An error occurred during translation: {e}")
        return "Error: Could not translate the text."

