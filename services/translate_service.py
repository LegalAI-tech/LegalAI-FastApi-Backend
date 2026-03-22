from pyexpat.errors import codes

from utils.logger import logger
from utils.llm_service import llm_generate

# Language code → display name mapping
LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "ur": "Urdu",
    "fr": "French",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "or": "Odia",
    "as": "Assamese",
}

_INSTALLED_LANGUAGES: dict = {}
_INITIALIZED: bool = False


def startup_install_languages(supported_codes: list = None):
    """
    Register supported languages.
    Gemini-based — no package downloads needed.
    """
    global _INITIALIZED, _INSTALLED_LANGUAGES

    if _INITIALIZED:
        logger.info("Translation service already initialized.")
        return

    from utils.config import settings

    codes = supported_codes or [
        c.strip() for c in settings.SUPPORTED_LANGUAGES.split(",") if c.strip()
    ]

    if "en" not in codes:
        codes.append("en")

    _INSTALLED_LANGUAGES.clear()
    _INSTALLED_LANGUAGES.update({
        code: LANGUAGE_NAMES.get(code, code.upper())
        for code in codes
    })

    _INITIALIZED = True
    logger.info(f"Translation service initialized: {list(_INSTALLED_LANGUAGES.keys())}")


def ensure_initialized():
    if not _INITIALIZED or not _INSTALLED_LANGUAGES:
        raise RuntimeError("Translation service not initialized")


def get_supported_languages() -> list:
    ensure_initialized()
    return list(_INSTALLED_LANGUAGES.keys())


def get_language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code, code.upper())


async def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """
    Core translation function using Gemini.
    Handles legal terminology, Indian language scripts, and formatted content.
    """
    ensure_initialized()

    if source_lang == target_lang:
        return text

    src_name = get_language_name(source_lang)
    tgt_name = get_language_name(target_lang)

    prompt = f"""Translate the following text from {src_name} to {tgt_name}.

Rules:
- Return ONLY the translated text, no explanations or prefixes
- Preserve all legal terminology, section numbers, and citations accurately
- Preserve formatting — markdown bold, bullet points, numbered lists
- Do not translate proper nouns like names, places, or court names
- If a legal term has no direct translation, keep the original term

Text to translate:
{text}

{tgt_name} Translation:"""

    translated = await llm_generate(prompt)

    if not translated or len(translated.strip()) < 3:
        raise RuntimeError(f"Empty translation result for {source_lang} → {target_lang}")

    # Strip any prefix the LLM may have added
    prefixes = [
        f"{tgt_name} Translation:",
        f"{tgt_name}:",
        "Translation:",
        "Here is the translation:",
        f"Here is the {tgt_name} translation:",
    ]
    for prefix in prefixes:
        if translated.lower().startswith(prefix.lower()):
            translated = translated[len(prefix):].strip()
            break

    logger.info(
        f"[TranslateService] {source_lang} → {target_lang} | "
        f"{len(text)} → {len(translated)} chars"
    )

    return translated.strip()


# import argostranslate.package
# import argostranslate.translate

# from utils.logger import logger
# from utils.config import settings

# _INSTALLED_LANGUAGES = {}
# _INITIALIZED = False


# def _install_package_if_needed(from_code: str, to_code: str, available_packages: list, installed_codes: set):
#     """Install translation package if missing."""
#     if (from_code, to_code) in installed_codes:
#         return

#     package_to_install = next(
#         (p for p in available_packages if p.from_code == from_code and p.to_code == to_code),
#         None
#     )

#     if package_to_install:
#         logger.info(f"Installing translation model: {from_code} -> {to_code}")
#         package_to_install.install()
#     else:
#         logger.warning(f"No package found for {from_code} -> {to_code}")


# def startup_install_languages():
#     """
#     Install and register translation models.

#     Safe to call multiple times.
#     """
#     global _INITIALIZED

#     if _INITIALIZED:
#         logger.info("Translation service already initialized.")
#         return

#     supported_codes = {c.strip() for c in settings.SUPPORTED_LANGUAGES.split(",") if c.strip()}
#     if not supported_codes:
#         logger.warning("No translation languages configured.")
#         return

#     logger.info(f"Initializing translation service for: {supported_codes}")

#     try:
#         argostranslate.package.update_package_index()

#         available_packages = argostranslate.package.get_available_packages()
#         installed_packages = argostranslate.package.get_installed_packages()

#         installed_codes = {(p.from_code, p.to_code) for p in installed_packages}

#         # Install bidirectional packages with English bridge
#         for code in supported_codes:
#             if code == "en":
#                 continue

#             _install_package_if_needed("en", code, available_packages, installed_codes)
#             _install_package_if_needed(code, "en", available_packages, installed_codes)

#         # Load registry
#         _INSTALLED_LANGUAGES.clear()

#         for lang in argostranslate.translate.get_installed_languages():
#             if lang.code in supported_codes:
#                 _INSTALLED_LANGUAGES[lang.code] = lang

#         if "en" not in _INSTALLED_LANGUAGES:
#             raise RuntimeError("English bridge language missing.")

#         logger.info(f"Translation registry ready: {list(_INSTALLED_LANGUAGES.keys())}")

#         _INITIALIZED = True

#     except Exception as e:
#         logger.error("Translation service initialization failed", exc_info=True)
#         raise RuntimeError("Translation initialization failed") from e


# def ensure_initialized():
#     """Guarantee translation models are ready."""
#     if not _INITIALIZED or not _INSTALLED_LANGUAGES:
#         raise RuntimeError("Translation service not initialized")


# def get_supported_languages():
#     """Return installed language codes."""
#     ensure_initialized()
#     return list(_INSTALLED_LANGUAGES.keys())


# def translate_text(text: str, source_lang: str, target_lang: str) -> str:
#     """
#     Perform raw translation.

#     No retries. No fallback. Pure engine execution.
#     """
#     ensure_initialized()

#     if source_lang == target_lang:
#         return text

#     if source_lang not in _INSTALLED_LANGUAGES or target_lang not in _INSTALLED_LANGUAGES:
#         raise ValueError(f"Unsupported languages: {source_lang} -> {target_lang}")

#     try:
#         # Direct translation if English involved
#         if source_lang == "en" or target_lang == "en":
#             logger.info(f"Direct translation: {source_lang} -> {target_lang}")
#             return argostranslate.translate.translate(text, source_lang, target_lang)

#         # Bridge via English
#         logger.info(f"Bridge translation: {source_lang} -> en -> {target_lang}")

#         intermediate = argostranslate.translate.translate(text, source_lang, "en")
#         return argostranslate.translate.translate(intermediate, "en", target_lang)

#     except Exception as e:
#         logger.error("Translation execution failed", exc_info=True)
#         raise RuntimeError("Translation engine failure") from e
