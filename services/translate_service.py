import argostranslate.package
import argostranslate.translate

from utils.logger import logger
from utils.config import settings

_INSTALLED_LANGUAGES = {}
_INITIALIZED = False


def _install_package_if_needed(from_code: str, to_code: str, available_packages: list, installed_codes: set):
    """Install translation package if missing."""
    if (from_code, to_code) in installed_codes:
        return

    package_to_install = next(
        (p for p in available_packages if p.from_code == from_code and p.to_code == to_code),
        None
    )

    if package_to_install:
        logger.info(f"Installing translation model: {from_code} -> {to_code}")
        package_to_install.install()
    else:
        logger.warning(f"No package found for {from_code} -> {to_code}")


def startup_install_languages():
    """
    Install and register translation models.

    Safe to call multiple times.
    """
    global _INITIALIZED

    if _INITIALIZED:
        logger.info("Translation service already initialized.")
        return

    supported_codes = {c.strip() for c in settings.SUPPORTED_LANGUAGES.split(",") if c.strip()}
    if not supported_codes:
        logger.warning("No translation languages configured.")
        return

    logger.info(f"Initializing translation service for: {supported_codes}")

    try:
        argostranslate.package.update_package_index()

        available_packages = argostranslate.package.get_available_packages()
        installed_packages = argostranslate.package.get_installed_packages()

        installed_codes = {(p.from_code, p.to_code) for p in installed_packages}

        # Install bidirectional packages with English bridge
        for code in supported_codes:
            if code == "en":
                continue

            _install_package_if_needed("en", code, available_packages, installed_codes)
            _install_package_if_needed(code, "en", available_packages, installed_codes)

        # Load registry
        _INSTALLED_LANGUAGES.clear()

        for lang in argostranslate.translate.get_installed_languages():
            if lang.code in supported_codes:
                _INSTALLED_LANGUAGES[lang.code] = lang

        if "en" not in _INSTALLED_LANGUAGES:
            raise RuntimeError("English bridge language missing.")

        logger.info(f"Translation registry ready: {list(_INSTALLED_LANGUAGES.keys())}")

        _INITIALIZED = True

    except Exception as e:
        logger.error("Translation service initialization failed", exc_info=True)
        raise RuntimeError("Translation initialization failed") from e


def ensure_initialized():
    """Guarantee translation models are ready."""
    if not _INITIALIZED or not _INSTALLED_LANGUAGES:
        raise RuntimeError("Translation service not initialized")


def get_supported_languages():
    """Return installed language codes."""
    ensure_initialized()
    return list(_INSTALLED_LANGUAGES.keys())


def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """
    Perform raw translation.

    No retries. No fallback. Pure engine execution.
    """
    ensure_initialized()

    if source_lang == target_lang:
        return text

    if source_lang not in _INSTALLED_LANGUAGES or target_lang not in _INSTALLED_LANGUAGES:
        raise ValueError(f"Unsupported languages: {source_lang} -> {target_lang}")

    try:
        # Direct translation if English involved
        if source_lang == "en" or target_lang == "en":
            logger.info(f"Direct translation: {source_lang} -> {target_lang}")
            return argostranslate.translate.translate(text, source_lang, target_lang)

        # Bridge via English
        logger.info(f"Bridge translation: {source_lang} -> en -> {target_lang}")

        intermediate = argostranslate.translate.translate(text, source_lang, "en")
        return argostranslate.translate.translate(intermediate, "en", target_lang)

    except Exception as e:
        logger.error("Translation execution failed", exc_info=True)
        raise RuntimeError("Translation engine failure") from e
