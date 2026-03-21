from typing import Dict, Any

from services.translate_service import translate_text
from utils.logger import logger


class TranslationAgent:

    def __init__(self, llm=None):
        # llm param kept for backward compatibility — not used
        pass

    # Public API

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        return await self.execute(context)

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:

        text = params.get("text", "")
        src  = params.get("source_lang")
        tgt  = params.get("target_lang")

        if not text or not src or not tgt:
            return self._error("Missing required parameters")

        if src == tgt:
            return self._success(text, meta={"skipped": True})

        logger.info(f"[TranslationAgent] {len(text)} chars | {src} → {tgt}")

        try:
            translated = await translate_text(text, src, tgt)
            return self._success(translated)

        except Exception as e:
            logger.error("Translation agent execution failure", exc_info=True)
            return self._error(
                f"Translation failed: {str(e)}",
                fallback=text
            )

    # Result Helpers

    def _success(self, output: str, meta: dict = None) -> Dict[str, Any]:
        return {
            "status": "success",
            "agent": "translation",
            "output": output,
            "metadata": meta or {}
        }

    def _error(self, message: str, fallback: str = None) -> Dict[str, Any]:
        return {
            "status": "error",
            "agent": "translation",
            "error": message,
            "fallback": fallback
        }
    


# import asyncio
# import hashlib
# from multiprocessing import context
# import re
# from typing import Dict, Any

# from services.translate_service import translate_text
# from utils.logger import logger
# from langchain_core.messages import HumanMessage


# class TranslationAgent:

#     def __init__(self, llm=None):
#         self.llm = llm
#         self._translation_failures = {}
#         self._max_failures_per_content = 2

    
#     # PUBLIC ENTRYPOINT
#     async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
#         return await self.execute(context)
    

#     async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
#         """
#         Translation agent execution entrypoint.
    
#         Responsibilities:
#         - Validate request
#         - Enforce retry/failure protection
#         - Route translation strategy
#         - Return structured orchestrator-safe result
#         """
    
#         # ---------- Extract params ----------
    
#         text = params.get("text", "")
#         src = params.get("source_lang")
#         tgt = params.get("target_lang")
    
#         # ---------- Validation ----------
    
#         if not text or not src or not tgt:
#             return self._error("Missing required parameters")
    
#         if src == tgt:
#             return self._success(text, meta={"skipped": True})
    
#         logger.info(f"[TranslationAgent] {len(text)} chars | {src} → {tgt}")
    
#         # ---------- Failure protection ----------
    
#         failure_key = self._create_failure_key(text, src, tgt)
    
#         if self._should_skip_translation(failure_key):
#             logger.warning("Skipping translation due to repeated failures")
#             return self._error(
#                 "Translation skipped due to repeated failures",
#                 fallback=text
#             )
    
#         # ---------- Strategy routing ----------
    
#         try:
        
#             result = await self._route_translation_strategy(text, src, tgt)
    
#             # ---------- Failure handling ----------
    
#             if result is None:
#                 self._record_translation_failure(failure_key)
    
#                 return self._error(
#                     "Translation failed after retry pipeline",
#                     fallback=text
#                 )
    
#             # ---------- Success ----------
    
#             return self._success(result)
    
#         # ---------- Safety net ----------
    
#         except Exception as e:
#             logger.error("Translation agent execution failure", exc_info=True)
    
#             self._record_translation_failure(failure_key)
    
#             return self._error(
#                 "Translation agent encountered an unexpected error",
#                 fallback=text
#             )


#     # STRATEGY ROUTER
#     async def _route_translation_strategy(self, text, src, tgt):

#         length = len(text)

#         if length <= 800:
#             return await self._attempt_translation_with_retry(text, src, tgt)

#         if length <= 2500:
#             return await self._translate_medium_text_with_retry(text, src, tgt)

#         condensed = self._condense_for_translation(text)
#         return await self._attempt_translation_with_retry(condensed, src, tgt)

    
#     # SERVICE BRIDGE
#     async def _call_service(self, text, src, tgt):

#         return await asyncio.get_running_loop().run_in_executor(
#             None,
#             translate_text,
#             text,
#             src,
#             tgt
#         )

#     # RESULT HELPERS
#     def _success(self, output, meta=None):

#         return {
#             "status": "success",
#             "agent": "translation",
#             "output": output,
#             "metadata": meta or {}
#         }

#     def _error(self, message, fallback=None):

#         return {
#             "status": "error",
#             "agent": "translation",
#             "error": message,
#             "fallback": fallback
#         }
    

#     def _create_failure_key(self, text: str, src: str, tgt: str) -> str:
#         content_hash = hashlib.sha1(text[:100].encode()).hexdigest()
#         return f"{content_hash}_{src}_{tgt}"


#     def _should_skip_translation(self, failure_key: str) -> bool:
#         """Check if we should skip translation due to repeated failures."""
#         failures = self._translation_failures.get(failure_key, 0)
#         return failures >= self._max_failures_per_content
    

#     def _record_translation_failure(self, failure_key: str):
#         """Record a translation failure."""
#         self._translation_failures[failure_key] = self._translation_failures.get(failure_key, 0) + 1
#         logger.warning(f"Translation failure recorded for key {failure_key}, total failures: {self._translation_failures[failure_key]}")


#     def _clean_text_for_translation(self, text: str) -> str:
#         """Enhanced cleaning to preserve content integrity while removing problematic patterns."""
        
#         cleaned = re.sub(r'\n{3,}', '\n\n', text)  # Limit line breaks
#         cleaned = re.sub(r'[ \t]+', ' ', cleaned)   # Normalize spaces
        
#         # Keep markdown formatting but simplify excessive formatting
#         cleaned = re.sub(r'\*{4,}', '***', cleaned)  # Limit asterisks to max 3
#         cleaned = re.sub(r'#{4,}', '###', cleaned)   # Limit hashes to max 3
#         cleaned = re.sub(r'_{4,}', '___', cleaned)   # Limit underscores to max 3
#         cleaned = re.sub(r'={4,}', '===', cleaned)   # Limit equals to max 3
        
#         return cleaned.strip()
    

#     def _aggressive_clean_text(self, text: str) -> str:
#         """More aggressive cleaning for retry attempts."""
#         # Start with basic cleaning
#         cleaned = self._clean_text_for_translation(text)
        
#         # Remove problematic patterns that might confuse translation models
#         cleaned = re.sub(r'[^\w\s\.\,\!\?\;\:\-\*\n\u0900-\u097F]', ' ', cleaned)
#         cleaned = re.sub(r'\*{3,}', '**', cleaned)  # Further limit asterisks
#         cleaned = re.sub(r'_{3,}', '__', cleaned)   # Further limit underscores
#         cleaned = re.sub(r'[ ]{2,}', ' ', cleaned)  # Multiple spaces to single
#         cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)  # Limit newlines
        
#         return cleaned.strip()
    

#     def _condense_for_translation(self, text: str) -> str:
#         """Intelligently condense large content for translation while preserving key information."""
#         logger.info(f"Condensing large content ({len(text)} chars) for translation")
        
#         # Extract key sections using pattern matching
#         condensed_parts = []
        
#         # 1. Extract Summary/Overview section (high priority)
#         summary_match = re.search(r'(?i)(summary|overview|abstract)[\s:]*\n*(.*?)(?=\n\n|\n[A-Z][A-Za-z\s]*:|\n\*\*|$)', text, re.DOTALL)
#         if summary_match:
#             condensed_parts.append(f"**Summary:** {summary_match.group(2).strip()[:400]}")
        
#         # 2. Extract Key Information/Findings (high priority)
#         key_info_match = re.search(r'(?i)(key\s*(?:information|findings|points|issues)|main\s*(?:points|issues|findings))[\s:]*\n*(.*?)(?=\n\n|\n[A-Z][A-Za-z\s]*:|\n\*\*|$)', text, re.DOTALL)
#         if key_info_match:
#             condensed_parts.append(f"**Key Information:** {key_info_match.group(2).strip()[:300]}")
        
#         # 3. Extract Parties/Stakeholders (legal documents)
#         parties_match = re.search(r'(?i)(parties|petitioner|respondent|plaintiff|defendant|stakeholders)[\s:]*\n*(.*?)(?=\n\n|\n[A-Z][A-Za-z\s]*:|\n\*\*|$)', text, re.DOTALL)
#         if parties_match:
#             condensed_parts.append(f"**Parties:** {parties_match.group(2).strip()[:200]}")
        
#         # 4. Extract Important Observations/Conclusions (medium priority)
#         observations_match = re.search(r'(?i)(observations|conclusions?|recommendations?)[\s:]*\n*(.*?)(?=\n\n|\n[A-Z][A-Za-z\s]*:|\n\*\*|$)', text, re.DOTALL)
#         if observations_match:
#             condensed_parts.append(f"**Observations:** {observations_match.group(2).strip()[:300]}")
        
#         # 5. If no structured content found, extract first few meaningful paragraphs
#         if not condensed_parts:
#             # Split into paragraphs and take first meaningful ones
#             paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
#             meaningful_content = []
#             char_count = 0
            
#             for para in paragraphs[:4]:  # Max 4 paragraphs
#                 if char_count + len(para) > 1000:  # Stay under 1000 chars
#                     break
#                 meaningful_content.append(para)
#                 char_count += len(para)
            
#             if meaningful_content:
#                 condensed_parts.append("**Document Content:**\n" + "\n\n".join(meaningful_content))
        
#         # Combine all parts
#         result = "\n\n".join(condensed_parts)
        
#         # Final length check and trim if necessary
#         if len(result) > 1200:
#             result = result[:1200] + "..."
        
#         logger.info(f"Condensed to {len(result)} chars for translation")
#         return result
    

#     def _is_translation_garbage(self, original: str, translated: str) -> bool:
#         """Enhanced garbage detection with stricter patterns matching your error case."""
#         if not translated or len(translated.strip()) < 5:
#             return True
        
#         # Calculate ratio of meaningful content
#         total_chars = len(translated)
#         if total_chars == 0:
#             return True
        
#         # STRICTER: Count problematic patterns
#         asterisk_count = len(re.findall(r'\*', translated))
#         underscore_count = len(re.findall(r'_', translated))
#         repeated_chars = len(re.findall(r'(.)\1{4,}', translated))  # 5+ repeated chars
        
#         # SPECIFIC PATTERNS from your error
#         specific_garbage_patterns = [
#             r'A person who is a person',
#             r'A person who has been a part',
#             r'A person who has been a very important, but is a very important',
#             r'a small, a small, a small',
#             r'To make a (?:good way|word|price|number|very easy)',
#             r'(?:A place of|Affected by) the first',
#             r'Affected by the scent of abbey',
#             r'To make a recessation',
#             r'\*{10,}',  # 10+ asterisks in sequence
#             r'_{10,}',   # 10+ underscores in sequence
#             r'(?:alt|abbey)\b',  # Known garbage words
#             r'\[+\]\s*\[+\]',  # Repeated [+] patterns
#         ]
        
#         garbage_matches = sum(len(re.findall(pattern, translated, re.IGNORECASE)) 
#                             for pattern in specific_garbage_patterns)
        
#         # STRICTER THRESHOLDS
#         if asterisk_count > total_chars * 0.15:  # More than 15% asterisks (was 30%)
#             logger.warning(f"Translation rejected: {asterisk_count/total_chars:.1%} asterisks")
#             return True
#         if underscore_count > total_chars * 0.15:  # More than 15% underscores  
#             logger.warning(f"Translation rejected: {underscore_count/total_chars:.1%} underscores")
#             return True
#         if repeated_chars > 5:  # Reduced from 10
#             logger.warning(f"Translation rejected: {repeated_chars} repeated character sequences")
#             return True
#         if garbage_matches > 0:  # ANY specific garbage patterns
#             logger.warning(f"Translation rejected: {garbage_matches} garbage pattern matches")
#             return True
        
#         # Check for excessive English in non-English translation
#         if translated and len(translated) > 20:
#             english_words = len(re.findall(r'\b[A-Za-z]{3,}\b', translated))
#             total_words = len(translated.split())
#             if total_words > 0 and english_words > total_words * 0.4:  # More than 40% English
#                 logger.warning(f"Translation rejected: {english_words/total_words:.1%} English words in translation")
#                 return True
            
#         return False
    

#     def _validate_translation_quality(self, original: str, translated: str) -> Dict[str, Any]:
#         """Enhanced comprehensive translation quality assessment."""
#         # Basic length check - translation shouldn't be drastically different in length
#         orig_len = len(original.split())
#         trans_len = len(translated.split())
        
#         length_ratio = trans_len / orig_len if orig_len > 0 else 0
        
#         # Quality indicators
#         quality_score = 1.0
#         issues = []
        
#         # Length ratio check (tighter bounds)
#         if length_ratio < 0.2 or length_ratio > 6.0:  # Adjusted from 0.3-5.0
#             quality_score -= 0.5
#             issues.append(f"Unusual length ratio: {length_ratio:.2f}")
        
#         # Character encoding issues
#         if 'ï¿½' in translated or '\ufffd' in translated:
#             quality_score -= 0.4
#             issues.append("Character encoding issues detected")
        
#         # Excessive formatting (stricter)
#         format_chars = len(re.findall(r'[*#_`=\-]{3,}', translated))
#         if format_chars > 10:  # Reduced from 20
#             quality_score -= 0.4
#             issues.append("Excessive formatting characters")
        
#         # Repeated patterns (more sensitive)
#         repeated_patterns = len(re.findall(r'(.{3,})\1{2,}', translated))
#         if repeated_patterns > 1:  # Reduced from 2
#             quality_score -= 0.5
#             issues.append("Repeated content patterns")
            
#         # NEW: Check for meaningless content
#         meaningless_ratio = len(re.findall(r'\b(?:the|a|is|to|of|and|in)\b', translated.lower())) / len(translated.split()) if translated else 0
#         if meaningless_ratio > 0.7:  # More than 70% common words
#             quality_score -= 0.3
#             issues.append("High ratio of meaningless words")
        
#         return {
#             "quality_score": max(0, quality_score),
#             "issues": issues,
#             "length_ratio": length_ratio,
#             "is_acceptable": quality_score > 0.6  # Raised threshold from 0.5
#         }


#     async def _attempt_translation_with_retry(self, text: str, src: str, tgt: str, max_attempts: int = 2) -> str:
#         """Attempt translation with progressive cleaning strategies and Gemini fallback."""
        
#         for attempt in range(max_attempts):
#             try:
#                 # Progressive cleaning strategies
#                 if attempt == 0:
#                     # First attempt: minimal cleaning
#                     clean_text = self._clean_text_for_translation(text)
#                     logger.info(f"Translation attempt {attempt + 1}: Using minimal cleaning")
#                 else:
#                     # Second attempt: aggressive cleaning
#                     clean_text = self._aggressive_clean_text(text)
#                     logger.info(f"Translation attempt {attempt + 1}: Using aggressive cleaning")
                    
#                 # Perform Argos translation
#                 result = await self._call_service(
#                     clean_text, src, tgt
#                 )
                
#                 # Check if translation is garbage
#                 if not self._is_translation_garbage(clean_text, result):
#                     # Additional quality check
#                     quality_info = self._validate_translation_quality(clean_text, result)
#                     if quality_info["is_acceptable"]:
#                         logger.info(f"Argos translation successful on attempt {attempt + 1} (quality: {quality_info['quality_score']:.2f})")
#                         return result
#                     else:
#                         logger.warning(f"Argos translation attempt {attempt + 1} failed quality check: {quality_info['issues']}")
#                 else:
#                     logger.warning(f"Argos translation attempt {attempt + 1} produced garbage output")
                    
#             except Exception as e:
#                 logger.error(f"Argos translation attempt {attempt + 1} failed with exception: {e}")
        
#         # All Argos attempts failed, try Gemini fallback
#         logger.info("All Argos translation attempts failed, trying Gemini fallback")
#         gemini_result = await self._gemini_translate_fallback(text, src, tgt)
        
#         if gemini_result:
#             return gemini_result
        
#         # Both Argos and Gemini failed
#         logger.error(f"All translation attempts (Argos + Gemini) failed for {src} -> {tgt}")
#         return None
    

#     async def _translate_medium_text_with_retry(self, text: str, src: str, tgt: str) -> str:
#         """Handle medium text translation with efficient paragraph-based chunking and retry logic."""
#         # Split by paragraphs (more efficient than sentences)
#         paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
#         translated_parts = []
#         current_chunk = ""
#         failed_chunks = 0
        
#         for paragraph in paragraphs:
#             # Build chunks of reasonable size (smaller chunks for better reliability)
#             if len(current_chunk + paragraph) < 600 or not current_chunk:  # Reduced from 800
#                 current_chunk += paragraph + "\n\n"
#             else:
#                 # Translate current chunk with retry
#                 if current_chunk.strip():
#                     chunk_result = await self._attempt_translation_with_retry(current_chunk.strip(), src, tgt, max_attempts=2)
                    
#                     if chunk_result is not None:
#                         translated_parts.append(chunk_result)
#                     else:
#                         logger.warning("Chunk translation failed after retries, keeping original")
#                         translated_parts.append(current_chunk.strip())
#                         failed_chunks += 1
                
#                 # Start new chunk
#                 current_chunk = paragraph + "\n\n"
        
#         # Don't forget the last chunk
#         if current_chunk.strip():
#             chunk_result = await self._attempt_translation_with_retry(current_chunk.strip(), src, tgt, max_attempts=2)
            
#             if chunk_result is not None:
#                 translated_parts.append(chunk_result)
#             else:
#                 translated_parts.append(current_chunk.strip())
#                 failed_chunks += 1
        
#         # If too many chunks failed, return None to indicate failure
#         if failed_chunks > len(translated_parts) * 0.5:  # More than 50% of chunks failed
#             logger.error(f"Too many chunk failures ({failed_chunks}/{len(translated_parts)}), rejecting translation")
#             return None
        
#         final_result = '\n\n'.join(translated_parts)
        
#         # Final quality assessment (more lenient for chunked translation)
#         if failed_chunks == 0:  # Only do quality check if no chunks failed
#             quality_info = self._validate_translation_quality(text, final_result)
#             if not quality_info["is_acceptable"]:
#                 logger.warning(f"Final chunked translation rejected due to quality issues: {quality_info['issues']}")
#                 return None
        
#         logger.info(f"Medium text translation completed in {len(translated_parts)} chunks ({failed_chunks} failed)")
#         return final_result


#     async def _gemini_translate_fallback(self, text: str, src: str, tgt: str) -> str:
#         """Use Gemini as translation fallback when Argos produces garbage."""
#         if not self.llm:
#             logger.warning("No LLM available for Gemini translation fallback")
#             return None
            
#         try:
#             # Language name mapping
#             lang_names = {
#                 'en': 'English', 
#                 'hi': 'Hindi', 
#                 'es': 'Spanish', 
#                 'fr': 'French',
#                 'bn': 'Bengali',
#                 'ur': 'Urdu'
#             }
            
#             src_name = lang_names.get(src, src.upper())
#             tgt_name = lang_names.get(tgt, tgt.upper())
            
#             prompt = f"Translate this text from {src_name} to {tgt_name}. Return only the translated text with no explanations, prefixes, or additional content:\n\n{text}"
            
#             response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            
#             if response and response.content:
#                 translated = response.content.strip()
                
#                 # Remove any unwanted prefixes that Gemini might add
#                 prefixes_to_remove = [
#                     f"Here is the translation from {src_name} to {tgt_name}:",
#                     f"Translation from {src_name} to {tgt_name}:",
#                     "Here is the translation:",
#                     "Translation:",
#                     f"{tgt_name} translation:",
#                     f"In {tgt_name}:"
#                 ]
                
#                 for prefix in prefixes_to_remove:
#                     if translated.lower().startswith(prefix.lower()):
#                         translated = translated[len(prefix):].strip()
#                         break
                
#                 # Quick validation that Gemini didn't produce garbage too
#                 if not self._is_translation_garbage(text, translated):
#                     logger.info("Gemini fallback translation successful")
#                     return translated
#                 else:
#                     logger.warning("Gemini also produced garbage translation")
#                     return None
            
#             return None
            
#         except Exception as e:
#             logger.error(f"Gemini translation fallback failed: {e}")
#             return None
