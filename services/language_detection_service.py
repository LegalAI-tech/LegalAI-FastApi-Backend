from typing import Optional, Dict, Any
from functools import lru_cache

from services.translate_service import _INSTALLED_LANGUAGES
from utils.logger import logger

# Global variables for lazy loading
_langdetect_available = False
_langdetect = None

def _initialize_langdetect():
    """Initialize langdetect library with lazy loading."""
    global _langdetect_available, _langdetect
    if _langdetect_available is not False:  # Already initialized or failed
        return _langdetect_available
    
    try:
        import langdetect  # noqa: F401  (availability check)
        from langdetect import detect, detect_langs, LangDetectException
        _langdetect = {
            'detect': detect,
            'detect_langs': detect_langs,
            'LangDetectException': LangDetectException
        }
        _langdetect_available = True
        logger.info("Language detection service initialized successfully")
        return True
    except ImportError:
        logger.warning("langdetect library not available. Install with: pip install langdetect")
        _langdetect_available = False
        return False
    except Exception as e:
        logger.error(f"Error initializing language detection: {e}")
        _langdetect_available = False
        return False

class LanguageDetectionService:
    def __init__(self):
        self.initialized = False
        
    def initialize(self) -> bool:
        """Initialize the language detection service."""
        if self.initialized:
            return True
            
        self.initialized = _initialize_langdetect()
        return self.initialized
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get actually installed translation languages with display names."""
        # Language code to display name mapping
        language_names = {
            'en': 'English',
            'hi': 'Hindi (हिंदी)',
            'fr': 'French (Français)',
            'ur': 'Urdu (اردو)',
            'tam': 'Tamil (தமிழ்)',
            'bn': 'Bengali (বাংলা)',
            'gu': 'Gujarati (ગુજરાતી)',
            'kn': 'Kannada (ಕನ್ನಡ)',
            'ml': 'Malayalam (മലയാളം)',
            'te': 'Telugu (తెలుగు)',
            'ta': 'Tamil (தமிழ்)',  # Alternative code for Tamil
            'es': 'Spanish (Español)',
            'de': 'German (Deutsch)',
            'it': 'Italian (Italiano)',
            'pt': 'Portuguese (Português)',
            'ru': 'Russian (Русский)',
            'ja': 'Japanese (日本語)',
            'ko': 'Korean (한국어)',
            'ar': 'Arabic (العربية)',
            'zh': 'Chinese (中文)',
            'th': 'Thai (ไทย)'
        }
        
        # Only return languages that are actually installed
        available_languages = {}
        for code in _INSTALLED_LANGUAGES.keys():
            display_name = language_names.get(code, code.upper())
            available_languages[code] = display_name
            
        logger.info(f"Available translation languages: {list(available_languages.keys())}")
        return available_languages
    
    @lru_cache(maxsize=1000)
    def detect_language(self, text: str, fallback: str = "en") -> Dict[str, Any]:
        """
        Detect the language of input text and map to available translation languages.
        
        Args:
            text: Input text to detect language for
            fallback: Fallback language code if detection fails
            
        Returns:
            Dict with detected language, confidence, and metadata
        """
        available_languages = self.get_supported_languages()
        
        if not self.initialize():
            logger.warning("Language detection not available, using fallback")
            return {
                "language": fallback,
                "confidence": 0.0,
                "method": "fallback",
                "supported": fallback in available_languages,
                "display_name": available_languages.get(fallback, fallback.upper())
            }
        
        # Clean and prepare text for detection
        clean_text = text.strip()
        if not clean_text or len(clean_text) < 10:
            logger.info("Text too short for reliable detection, using fallback")
            return {
                "language": fallback,
                "confidence": 0.5,
                "method": "short_text_fallback",
                "supported": fallback in available_languages,
                "display_name": available_languages.get(fallback, fallback.upper())
            }
        
        try:
            # Use detect_langs for confidence scores
            detected_langs = _langdetect['detect_langs'](clean_text)
            
            if not detected_langs:
                raise _langdetect['LangDetectException']("No languages detected")
            
            # Get the most confident detection
            best_detection = detected_langs[0]
            detected_code = best_detection.lang
            confidence = best_detection.prob
            
            # Map certain language codes to our supported codes
            code_mapping = {
                'ta': 'tam',  # Tamil alternative code
            }
            detected_code = code_mapping.get(detected_code, detected_code)
            
            # Check if detected language is in our available translation set
            is_supported = detected_code in available_languages
            method = "langdetect"
            
            # If detected language is not available for translation, use fallback
            if not is_supported:
                logger.info(f"Detected language '{detected_code}' not available for translation, using fallback '{fallback}'")
                detected_code = fallback
                confidence = 0.6  # Lower confidence since we're using fallback
                method = "detected_but_unavailable"
            
            return {
                "language": detected_code,
                "confidence": round(confidence, 3),
                "method": method,
                "supported": detected_code in available_languages,
                "display_name": available_languages.get(detected_code, detected_code.upper()),
                "alternatives": [
                    {
                        "language": lang.lang,
                        "confidence": round(lang.prob, 3),
                        "supported": lang.lang in available_languages
                    }
                    for lang in detected_langs[1:3]  # Top 2 alternatives
                ]
            }
            
        except Exception as e:
            logger.warning(f"Language detection failed: {e}, using fallback")
            return {
                "language": fallback,
                "confidence": 0.1,
                "method": "detection_failed",
                "supported": fallback in available_languages,
                "display_name": available_languages.get(fallback, fallback.upper()),
                "error": str(e)
            }
    
    def infer_output_language(self, input_text: str, detected_input_lang: str, 
                            user_preferences: Optional[Dict] = None) -> str:
        """
        Infer the desired output language based on input and user preferences.
        Only returns languages that are available for translation.
        
        Args:
            input_text: The input text
            detected_input_lang: Detected input language
            user_preferences: User's language preferences
            
        Returns:
            Inferred output language code (guaranteed to be available)
        """
        available_languages = self.get_supported_languages()
        
        # Check for explicit language requests in the text
        language_keywords = {
            'hi': ['hindi', 'हिंदी', 'हिन्दी', 'में दो', 'में बताओ', 'में दें', 'हिंदी में'],
            'en': ['english', 'in english', 'english me', 'अंग्रेजी में'],
            'ur': ['urdu', 'اردو', 'اردو میں'],
            'fr': ['french', 'français', 'en français'],
            'tam': ['tamil', 'தமிழ்', 'தமிழில்'],
            'bn': ['bengali', 'bangla', 'বাংলা', 'বাংলায়'],
            'gu': ['gujarati', 'ગુજરાતી', 'ગુજરાતીમાં'],
            'kn': ['kannada', 'ಕನ್ನಡ', 'ಕನ್ನಡದಲ್ಲಿ'],
            'ml': ['malayalam', 'മലയാളം', 'മലയാളത്തിൽ'],
            'te': ['telugu', 'తెలుగు', 'తెలుగులో']
        }
        
        text_lower = input_text.lower()
        
        # Check for explicit language requests
        for lang_code, keywords in language_keywords.items():
            if lang_code in available_languages:  # Only check available languages
                if any(keyword in text_lower for keyword in keywords):
                    return lang_code
        
        # Use user preferences if available and supported
        if user_preferences and user_preferences.get('preferred_output_language'):
            pref_lang = user_preferences['preferred_output_language']
            if pref_lang in available_languages:
                return pref_lang
        
        # If input language is available and different from English, keep it
        if detected_input_lang in available_languages and detected_input_lang != 'en':
            return detected_input_lang
        
        # Default to English if available, otherwise first available language
        if 'en' in available_languages:
            return 'en'
        elif available_languages:
            return next(iter(available_languages.keys()))
        else:
            # This should never happen if translation service is working
            logger.error("No translation languages available!")
            return 'en'
    
    def is_translation_needed(self, source_lang: str, target_lang: str) -> bool:
        """Check if translation is actually needed between two languages."""
        if source_lang == target_lang:
            return False
        
        # Handle alternative language codes
        code_mapping = {
            'ta': 'tam',
            'tam': 'ta'
        }
        
        normalized_source = code_mapping.get(source_lang, source_lang)
        normalized_target = code_mapping.get(target_lang, target_lang)
        
        return normalized_source != normalized_target
    
    def get_language_options_for_frontend(self) -> Dict[str, Any]:
        """Get language options formatted for frontend dropdowns."""
        available_languages = self.get_supported_languages()
        
        # Format for frontend consumption
        options = []
        for code, display_name in available_languages.items():
            options.append({
                "code": code,
                "name": display_name,
                "native_name": display_name.split('(')[1].rstrip(')') if '(' in display_name else display_name
            })
        
        # Sort by display name
        options.sort(key=lambda x: x['name'])
        
        return {
            "total_languages": len(options),
            "languages": options,
            "default_input": "en",
            "default_output": "en"
        }

# Global instance
language_detection_service = LanguageDetectionService()