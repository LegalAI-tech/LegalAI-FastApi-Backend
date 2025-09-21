import asyncio
import json
import uuid
import hashlib  # NEW: Added for document deduplication
from typing import Any, Dict, List, Optional
from pathlib import Path
import re
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from services.chatbot_service import get_chatbot_response
from services.rag_service import rag_service
from services.translate_service import translate_text, _INSTALLED_LANGUAGES
from services.docgen_service import generate_document
from utils.logger import logger
from utils.config import settings


# --- NEW: DOCUMENT DEDUPLICATION SERVICE ---
class DocumentDeduplicationService:
    def __init__(self):
        self.document_hashes = {}  # hash -> document_id mapping
        self.document_metadata = {}  # document_id -> metadata mapping
    
    def get_content_hash(self, content: bytes) -> str:
        """Generate SHA256 hash for document content."""
        return hashlib.sha256(content).hexdigest()
    
    def check_duplicate(self, content: bytes, filename: str) -> Optional[str]:
        """Check if document already exists, return existing document_id if found."""
        content_hash = self.get_content_hash(content)
        
        if content_hash in self.document_hashes:
            existing_doc_id = self.document_hashes[content_hash]
            logger.info(f"Duplicate document detected: {filename} matches existing document {existing_doc_id}")
            return existing_doc_id
        
        return None
    
    def register_document(self, content: bytes, filename: str, document_id: str):
        """Register a new document in the deduplication cache."""
        content_hash = self.get_content_hash(content)
        self.document_hashes[content_hash] = document_id
        self.document_metadata[document_id] = {
            'filename': filename,
            'hash': content_hash,
            'uploaded_at': datetime.utcnow()
        }
        logger.info(f"Registered document {document_id} with hash {content_hash[:8]}...")

    def get_document_metadata(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a document."""
        return self.document_metadata.get(document_id)

    def remove_document(self, document_id: str):
        """Remove document from deduplication cache."""
        metadata = self.document_metadata.get(document_id)
        if metadata:
            content_hash = metadata['hash']
            # Remove from both mappings
            if content_hash in self.document_hashes:
                del self.document_hashes[content_hash]
            del self.document_metadata[document_id]
            logger.info(f"Removed document {document_id} from deduplication cache")

    def clear_cache(self):
        """Clear all cached document data."""
        self.document_hashes.clear()
        self.document_metadata.clear()
        logger.info("Document deduplication cache cleared")


# NEW: Global deduplication service
doc_dedup_service = DocumentDeduplicationService()
# --- END NEW SECTION ---


class AsyncAgentTool:
    def __init__(self, name: str, description: str, parameter_schema: str = "{}"):
        self.name = name
        self.description = description
        self.parameter_schema = parameter_schema

    async def execute(self, params: Dict[str, Any]) -> Any:
        raise NotImplementedError


class GeneralChatTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "general_chat",
            "Answer general questions as a Legal AI assistant.",
            '{"user_question": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> str:
        prompt = params.get("user_question", "").strip()
        if not prompt:
            return "Error: Please provide a question."
        return await get_chatbot_response(prompt)


class DocumentAnalysisTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "document_analysis",
            "Get analysis for a document.",
            '{"document_id": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> str:
        doc_id = params.get("document_id", "").strip() if params.get("document_id") else ""
        if not doc_id:
            return "Error: Document ID is required for document analysis."
        return await rag_service.get_suggestions_for_document(doc_id)


class RagChatTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "rag_chat",
            "Answer questions about a document.",
            '{"document_id": "str", "question": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        doc_id = params.get("document_id")
        question = params.get("question", "").strip() if params.get("question") else ""
        
        # Handle None or empty document_id
        if not doc_id or (isinstance(doc_id, str) and not doc_id.strip()):
            return {
                "answer": "Error: Document ID is required to answer questions about a document.",
                "sources": "",
                "status": "error"
            }
        
        doc_id = doc_id.strip() if isinstance(doc_id, str) else str(doc_id)
        
        if not question:
            return {
                "answer": "Error: Question is required.",
                "sources": "",
                "status": "error"
            }
            
        # Warm-up RAG index for the first query
        try:
            await rag_service.answer_query(" ", doc_id)
        except Exception as e:
            logger.warning(f"RAG warm-up query failed: {e}")
    
        return await rag_service.answer_query(question, doc_id)


class BatchQuestionsTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "batch_questions",
            "Answer multiple questions about a document.",
            '{"document_id": "str", "questions": ["str", ...]}'
        )

    async def execute(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        doc_id = params.get("document_id")
        questions = params.get("questions", [])
        
        # Handle None or empty document_id
        if not doc_id or (isinstance(doc_id, str) and not doc_id.strip()):
            return [{
                "question": "",
                "answer": "Error: Document ID is required to answer questions about a document.",
                "status": "error",
                "sources": ""
            }]
        
        doc_id = doc_id.strip() if isinstance(doc_id, str) else str(doc_id)
        
        if not isinstance(questions, list) or not questions:
            return [{
                "question": "",
                "answer": "Error: Questions are required.",
                "status": "error",
                "sources": ""
            }]
            
        results: List[Dict[str, Any]] = []
        for q in questions:
            res = await rag_service.answer_query(q, doc_id)
            if isinstance(res, dict):
                results.append({
                    "question": q,
                    "answer": res.get("answer", ""),
                    "status": res.get("status", ""),
                    "sources": res.get("sources", "")
                })
            else:
                results.append({
                    "question": q,
                    "answer": str(res),
                    "status": "success",
                    "sources": ""
                })
        return results


class TranslateTool(AsyncAgentTool):
    def __init__(self, llm=None):
        super().__init__(
            "translate_text",
            "Translate text between languages.",
            '{"text": "str", "source_lang": "str", "target_lang": "str"}'
        )
        self.llm = llm
        # Add failure tracking to prevent repeated bad translations
        self._translation_failures = {}
        self._max_failures_per_content = 2

    def _clean_text_for_translation(self, text: str) -> str:
        """Enhanced cleaning to preserve content integrity while removing problematic patterns."""
        # Only remove excessive whitespace and normalize line breaks
        cleaned = re.sub(r'\n{3,}', '\n\n', text)  # Limit line breaks
        cleaned = re.sub(r'[ \t]+', ' ', cleaned)   # Normalize spaces
        
        # Keep markdown formatting but simplify excessive formatting
        cleaned = re.sub(r'\*{4,}', '***', cleaned)  # Limit asterisks to max 3
        cleaned = re.sub(r'#{4,}', '###', cleaned)   # Limit hashes to max 3
        cleaned = re.sub(r'_{4,}', '___', cleaned)   # Limit underscores to max 3
        cleaned = re.sub(r'={4,}', '===', cleaned)   # Limit equals to max 3
        
        return cleaned.strip()

    def _aggressive_clean_text(self, text: str) -> str:
        """More aggressive cleaning for retry attempts."""
        # Start with basic cleaning
        cleaned = self._clean_text_for_translation(text)
        
        # Remove problematic patterns that might confuse translation models
        cleaned = re.sub(r'[^\w\s\.\,\!\?\;\:\-\*\n\u0900-\u097F]', ' ', cleaned)
        cleaned = re.sub(r'\*{3,}', '**', cleaned)  # Further limit asterisks
        cleaned = re.sub(r'_{3,}', '__', cleaned)   # Further limit underscores
        cleaned = re.sub(r'[ ]{2,}', ' ', cleaned)  # Multiple spaces to single
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)  # Limit newlines
        
        return cleaned.strip()

    def _condense_for_translation(self, text: str) -> str:
        """Intelligently condense large content for translation while preserving key information."""
        logger.info(f"Condensing large content ({len(text)} chars) for translation")
        
        # Extract key sections using pattern matching
        condensed_parts = []
        
        # 1. Extract Summary/Overview section (high priority)
        summary_match = re.search(r'(?i)(summary|overview|abstract)[\s:]*\n*(.*?)(?=\n\n|\n[A-Z][A-Za-z\s]*:|\n\*\*|$)', text, re.DOTALL)
        if summary_match:
            condensed_parts.append(f"**Summary:** {summary_match.group(2).strip()[:400]}")
        
        # 2. Extract Key Information/Findings (high priority)
        key_info_match = re.search(r'(?i)(key\s*(?:information|findings|points|issues)|main\s*(?:points|issues|findings))[\s:]*\n*(.*?)(?=\n\n|\n[A-Z][A-Za-z\s]*:|\n\*\*|$)', text, re.DOTALL)
        if key_info_match:
            condensed_parts.append(f"**Key Information:** {key_info_match.group(2).strip()[:300]}")
        
        # 3. Extract Parties/Stakeholders (legal documents)
        parties_match = re.search(r'(?i)(parties|petitioner|respondent|plaintiff|defendant|stakeholders)[\s:]*\n*(.*?)(?=\n\n|\n[A-Z][A-Za-z\s]*:|\n\*\*|$)', text, re.DOTALL)
        if parties_match:
            condensed_parts.append(f"**Parties:** {parties_match.group(2).strip()[:200]}")
        
        # 4. Extract Important Observations/Conclusions (medium priority)
        observations_match = re.search(r'(?i)(observations|conclusions?|recommendations?)[\s:]*\n*(.*?)(?=\n\n|\n[A-Z][A-Za-z\s]*:|\n\*\*|$)', text, re.DOTALL)
        if observations_match:
            condensed_parts.append(f"**Observations:** {observations_match.group(2).strip()[:300]}")
        
        # 5. If no structured content found, extract first few meaningful paragraphs
        if not condensed_parts:
            # Split into paragraphs and take first meaningful ones
            paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
            meaningful_content = []
            char_count = 0
            
            for para in paragraphs[:4]:  # Max 4 paragraphs
                if char_count + len(para) > 1000:  # Stay under 1000 chars
                    break
                meaningful_content.append(para)
                char_count += len(para)
            
            if meaningful_content:
                condensed_parts.append("**Document Content:**\n" + "\n\n".join(meaningful_content))
        
        # Combine all parts
        result = "\n\n".join(condensed_parts)
        
        # Final length check and trim if necessary
        if len(result) > 1200:
            result = result[:1200] + "..."
        
        logger.info(f"Condensed to {len(result)} chars for translation")
        return result

    def _is_translation_garbage(self, original: str, translated: str) -> bool:
        """Enhanced garbage detection with stricter patterns matching your error case."""
        if not translated or len(translated.strip()) < 5:
            return True
        
        # Calculate ratio of meaningful content
        total_chars = len(translated)
        if total_chars == 0:
            return True
        
        # STRICTER: Count problematic patterns
        asterisk_count = len(re.findall(r'\*', translated))
        underscore_count = len(re.findall(r'_', translated))
        repeated_chars = len(re.findall(r'(.)\1{4,}', translated))  # 5+ repeated chars
        
        # SPECIFIC PATTERNS from your error
        specific_garbage_patterns = [
            r'A person who is a person',
            r'A person who has been a part',
            r'A person who has been a very important, but is a very important',
            r'a small, a small, a small',
            r'To make a (?:good way|word|price|number|very easy)',
            r'(?:A place of|Affected by) the first',
            r'Affected by the scent of abbey',
            r'To make a recessation',
            r'\*{10,}',  # 10+ asterisks in sequence
            r'_{10,}',   # 10+ underscores in sequence
            r'(?:alt|abbey)\b',  # Known garbage words
            r'\[+\]\s*\[+\]',  # Repeated [+] patterns
        ]
        
        garbage_matches = sum(len(re.findall(pattern, translated, re.IGNORECASE)) 
                            for pattern in specific_garbage_patterns)
        
        # STRICTER THRESHOLDS
        if asterisk_count > total_chars * 0.15:  # More than 15% asterisks (was 30%)
            logger.warning(f"Translation rejected: {asterisk_count/total_chars:.1%} asterisks")
            return True
        if underscore_count > total_chars * 0.15:  # More than 15% underscores  
            logger.warning(f"Translation rejected: {underscore_count/total_chars:.1%} underscores")
            return True
        if repeated_chars > 5:  # Reduced from 10
            logger.warning(f"Translation rejected: {repeated_chars} repeated character sequences")
            return True
        if garbage_matches > 0:  # ANY specific garbage patterns
            logger.warning(f"Translation rejected: {garbage_matches} garbage pattern matches")
            return True
        
        # Check for excessive English in non-English translation
        if translated and len(translated) > 20:
            english_words = len(re.findall(r'\b[A-Za-z]{3,}\b', translated))
            total_words = len(translated.split())
            if total_words > 0 and english_words > total_words * 0.4:  # More than 40% English
                logger.warning(f"Translation rejected: {english_words/total_words:.1%} English words in translation")
                return True
            
        return False

    def _validate_translation_quality(self, original: str, translated: str) -> Dict[str, Any]:
        """Enhanced comprehensive translation quality assessment."""
        # Basic length check - translation shouldn't be drastically different in length
        orig_len = len(original.split())
        trans_len = len(translated.split())
        
        length_ratio = trans_len / orig_len if orig_len > 0 else 0
        
        # Quality indicators
        quality_score = 1.0
        issues = []
        
        # Length ratio check (tighter bounds)
        if length_ratio < 0.2 or length_ratio > 6.0:  # Adjusted from 0.3-5.0
            quality_score -= 0.5
            issues.append(f"Unusual length ratio: {length_ratio:.2f}")
        
        # Character encoding issues
        if 'ï¿½' in translated or '\ufffd' in translated:
            quality_score -= 0.4
            issues.append("Character encoding issues detected")
        
        # Excessive formatting (stricter)
        format_chars = len(re.findall(r'[*#_`=\-]{3,}', translated))
        if format_chars > 10:  # Reduced from 20
            quality_score -= 0.4
            issues.append("Excessive formatting characters")
        
        # Repeated patterns (more sensitive)
        repeated_patterns = len(re.findall(r'(.{3,})\1{2,}', translated))
        if repeated_patterns > 1:  # Reduced from 2
            quality_score -= 0.5
            issues.append("Repeated content patterns")
            
        # NEW: Check for meaningless content
        meaningless_ratio = len(re.findall(r'\b(?:the|a|is|to|of|and|in)\b', translated.lower())) / len(translated.split()) if translated else 0
        if meaningless_ratio > 0.7:  # More than 70% common words
            quality_score -= 0.3
            issues.append("High ratio of meaningless words")
        
        return {
            "quality_score": max(0, quality_score),
            "issues": issues,
            "length_ratio": length_ratio,
            "is_acceptable": quality_score > 0.6  # Raised threshold from 0.5
        }

    def _create_failure_key(self, text: str, src: str, tgt: str) -> str:
        """Create a key for tracking translation failures."""
        # Use first 100 chars hash to identify similar content
        content_hash = hash(text[:100])
        return f"{content_hash}_{src}_{tgt}"

    def _should_skip_translation(self, failure_key: str) -> bool:
        """Check if we should skip translation due to repeated failures."""
        failures = self._translation_failures.get(failure_key, 0)
        return failures >= self._max_failures_per_content

    def _record_translation_failure(self, failure_key: str):
        """Record a translation failure."""
        self._translation_failures[failure_key] = self._translation_failures.get(failure_key, 0) + 1
        logger.warning(f"Translation failure recorded for key {failure_key}, total failures: {self._translation_failures[failure_key]}")

    async def _gemini_translate_fallback(self, text: str, src: str, tgt: str) -> str:
        """Use Gemini as translation fallback when Argos produces garbage."""
        if not self.llm:
            logger.warning("No LLM available for Gemini translation fallback")
            return None
            
        try:
            # Language name mapping
            lang_names = {
                'en': 'English', 
                'hi': 'Hindi', 
                'es': 'Spanish', 
                'fr': 'French',
                'bn': 'Bengali',
                'ur': 'Urdu'
            }
            
            src_name = lang_names.get(src, src.upper())
            tgt_name = lang_names.get(tgt, tgt.upper())
            
            prompt = f"Translate this text from {src_name} to {tgt_name}. Return only the translated text with no explanations, prefixes, or additional content:\n\n{text}"
            
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            
            if response and response.content:
                translated = response.content.strip()
                
                # Remove any unwanted prefixes that Gemini might add
                prefixes_to_remove = [
                    f"Here is the translation from {src_name} to {tgt_name}:",
                    f"Translation from {src_name} to {tgt_name}:",
                    "Here is the translation:",
                    "Translation:",
                    f"{tgt_name} translation:",
                    f"In {tgt_name}:"
                ]
                
                for prefix in prefixes_to_remove:
                    if translated.lower().startswith(prefix.lower()):
                        translated = translated[len(prefix):].strip()
                        break
                
                # Quick validation that Gemini didn't produce garbage too
                if not self._is_translation_garbage(text, translated):
                    logger.info("Gemini fallback translation successful")
                    return translated
                else:
                    logger.warning("Gemini also produced garbage translation")
                    return None
            
            return None
            
        except Exception as e:
            logger.error(f"Gemini translation fallback failed: {e}")
            return None

    async def _attempt_translation_with_retry(self, text: str, src: str, tgt: str, max_attempts: int = 2) -> str:
        """Attempt translation with progressive cleaning strategies and Gemini fallback."""
        
        for attempt in range(max_attempts):
            try:
                # Progressive cleaning strategies
                if attempt == 0:
                    # First attempt: minimal cleaning
                    clean_text = self._clean_text_for_translation(text)
                    logger.info(f"Translation attempt {attempt + 1}: Using minimal cleaning")
                else:
                    # Second attempt: aggressive cleaning
                    clean_text = self._aggressive_clean_text(text)
                    logger.info(f"Translation attempt {attempt + 1}: Using aggressive cleaning")
                    
                # Perform Argos translation
                result = await asyncio.get_event_loop().run_in_executor(
                    None, translate_text, clean_text, src, tgt
                )
                
                # Check if translation is garbage
                if not self._is_translation_garbage(clean_text, result):
                    # Additional quality check
                    quality_info = self._validate_translation_quality(clean_text, result)
                    if quality_info["is_acceptable"]:
                        logger.info(f"Argos translation successful on attempt {attempt + 1} (quality: {quality_info['quality_score']:.2f})")
                        return result
                    else:
                        logger.warning(f"Argos translation attempt {attempt + 1} failed quality check: {quality_info['issues']}")
                else:
                    logger.warning(f"Argos translation attempt {attempt + 1} produced garbage output")
                    
            except Exception as e:
                logger.error(f"Argos translation attempt {attempt + 1} failed with exception: {e}")
        
        # All Argos attempts failed, try Gemini fallback
        logger.info("All Argos translation attempts failed, trying Gemini fallback")
        gemini_result = await self._gemini_translate_fallback(text, src, tgt)
        
        if gemini_result:
            return gemini_result
        
        # Both Argos and Gemini failed
        logger.error(f"All translation attempts (Argos + Gemini) failed for {src} -> {tgt}")
        return None

    async def execute(self, params: Dict[str, Any]) -> str:
        text = params.get("text", "")
        src = params.get("source_lang", "en")
        tgt = params.get("target_lang", "")
        
        if not text or not src or not tgt:
            return "Error: text, source_lang, and target_lang are required."
        
        if src == tgt:
            return text
            
        logger.info(f"Translating {len(text)} chars from {src} to {tgt}")
        
        # Create failure tracking key
        failure_key = self._create_failure_key(text, src, tgt)
        
        # Check if we should skip this translation due to repeated failures
        if self._should_skip_translation(failure_key):
            logger.warning(f"Skipping translation due to {self._translation_failures[failure_key]} previous failures")
            return f"{text}\n\n[Note: Translation skipped due to repeated failures - showing original text]"
        
        try:
            # Smart content handling based on size with retry logic
            if len(text) <= 800:
                # Small content - direct translation with retry
                logger.info("Using direct translation with retry for small content")
                result = await self._attempt_translation_with_retry(text, src, tgt)
                
                if result is None:
                    # Translation failed after retries
                    self._record_translation_failure(failure_key)
                    return f"{text}\n\n[Note: Translation failed after multiple attempts, showing original text]"
                
                logger.info("Direct translation completed successfully")
                return result
            
            elif len(text) <= 2500:
                # Medium content - efficient paragraph chunking with retry
                logger.info("Using paragraph-based chunking with retry for medium content")
                result = await self._translate_medium_text_with_retry(text, src, tgt)
                
                if result is None:
                    self._record_translation_failure(failure_key)
                    return f"{text}\n\n[Note: Translation failed after multiple attempts, showing original text]"
                    
                return result
            
            else:
                # Large content - condense first, then translate with retry
                logger.info(f"Using condensation with retry for large content ({len(text)} chars)")
                condensed_text = self._condense_for_translation(text)
                
                result = await self._attempt_translation_with_retry(condensed_text, src, tgt)
                
                if result is None:
                    self._record_translation_failure(failure_key)
                    return f"{condensed_text}\n\n[Note: Translation failed after multiple attempts, showing condensed original]"
                
                # Add note about condensation
                result = f"{result}\n\n[Note: Condensed summary translated to {tgt.upper()}]"
                logger.info("Condensed translation completed successfully")
                return result
                
        except Exception as e:
            logger.error(f"Translation failed with exception: {e}")
            self._record_translation_failure(failure_key)
            return f"{text}\n\n[Note: Translation error occurred, showing original text]"

    async def _translate_medium_text_with_retry(self, text: str, src: str, tgt: str) -> str:
        """Handle medium text translation with efficient paragraph-based chunking and retry logic."""
        # Split by paragraphs (more efficient than sentences)
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        translated_parts = []
        current_chunk = ""
        failed_chunks = 0
        
        for paragraph in paragraphs:
            # Build chunks of reasonable size (smaller chunks for better reliability)
            if len(current_chunk + paragraph) < 600 or not current_chunk:  # Reduced from 800
                current_chunk += paragraph + "\n\n"
            else:
                # Translate current chunk with retry
                if current_chunk.strip():
                    chunk_result = await self._attempt_translation_with_retry(current_chunk.strip(), src, tgt, max_attempts=2)
                    
                    if chunk_result is not None:
                        translated_parts.append(chunk_result)
                    else:
                        logger.warning("Chunk translation failed after retries, keeping original")
                        translated_parts.append(current_chunk.strip())
                        failed_chunks += 1
                
                # Start new chunk
                current_chunk = paragraph + "\n\n"
        
        # Don't forget the last chunk
        if current_chunk.strip():
            chunk_result = await self._attempt_translation_with_retry(current_chunk.strip(), src, tgt, max_attempts=2)
            
            if chunk_result is not None:
                translated_parts.append(chunk_result)
            else:
                translated_parts.append(current_chunk.strip())
                failed_chunks += 1
        
        # If too many chunks failed, return None to indicate failure
        if failed_chunks > len(translated_parts) * 0.5:  # More than 50% of chunks failed
            logger.error(f"Too many chunk failures ({failed_chunks}/{len(translated_parts)}), rejecting translation")
            return None
        
        final_result = '\n\n'.join(translated_parts)
        
        # Final quality assessment (more lenient for chunked translation)
        if failed_chunks == 0:  # Only do quality check if no chunks failed
            quality_info = self._validate_translation_quality(text, final_result)
            if not quality_info["is_acceptable"]:
                logger.warning(f"Final chunked translation rejected due to quality issues: {quality_info['issues']}")
                return None
        
        logger.info(f"Medium text translation completed in {len(translated_parts)} chunks ({failed_chunks} failed)")
        return final_result


class GenerateDocumentTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "generate_document",
            "Generate a document from a template.",
            '{"template_name": "str", "template_data": "dict"}'
        )

    async def execute(self, params: Dict[str, Any]) -> str:
        tpl = params.get("template_name", "").strip()
        data = params.get("template_data", {})
        if not tpl:
            return "Error: template_name is required."
        return await generate_document(tpl, data)


class DocumentInfoTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_document_info",
            "Get document metadata.",
            '{"document_id": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        doc_id = params.get("document_id", "").strip() if params.get("document_id") else ""
        
        # NEW: Include deduplication metadata in document info
        base_info = {
            "document_id": doc_id,
            "chunk_count": rag_service._get_document_chunk_count(doc_id),
            **rag_service.get_indexing_status()
        }
        
        # Add deduplication metadata if available
        dedup_metadata = doc_dedup_service.get_document_metadata(doc_id)
        if dedup_metadata:
            base_info.update({
                "deduplication_info": {
                    "filename": dedup_metadata.get('filename'),
                    "content_hash": dedup_metadata.get('hash', '')[:12] + "...",  # Show first 12 chars
                    "uploaded_at": dedup_metadata.get('uploaded_at').isoformat() if dedup_metadata.get('uploaded_at') else None,
                    "is_duplicate": False  # This document is the original
                }
            })
        
        return base_info


class GetTemplatesTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_available_templates",
            "List template files.",
            "{}"
        )

    async def execute(self, params: Dict[str, Any]) -> List[str]:
        tpl_dir = Path(__file__).parent.parent / "templates"
        if not tpl_dir.exists():
            return []
        return [f.name for f in tpl_dir.glob("*.j2")]


class GetLanguagesTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_supported_languages",
            "List supported translation languages.",
            "{}"
        )

    async def execute(self, params: Dict[str, Any]) -> List[str]:
        return list(_INSTALLED_LANGUAGES.keys())


class GetStatusTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_system_status",
            "Get system status.",
            "{}"
        )

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "rag_service": rag_service.get_indexing_status(),
            "translation_service": list(_INSTALLED_LANGUAGES.keys()),
            "agent_service": True,
            # NEW: Add deduplication service status
            "deduplication_service": {
                "active": True,
                "cached_documents": len(doc_dedup_service.document_metadata),
                "cached_hashes": len(doc_dedup_service.document_hashes)
            }
        }


# NEW: Document Deduplication Tool
class DocumentDeduplicationTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "check_document_duplicate",
            "Check if a document is a duplicate of an existing document.",
            '{"content": "bytes", "filename": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        content = params.get("content")
        filename = params.get("filename", "unknown")
        
        if not content:
            return {
                "is_duplicate": False,
                "error": "Content is required for duplicate check"
            }
        
        try:
            # Convert content to bytes if it's a string
            if isinstance(content, str):
                content = content.encode('utf-8')
            
            existing_doc_id = doc_dedup_service.check_duplicate(content, filename)
            
            if existing_doc_id:
                metadata = doc_dedup_service.get_document_metadata(existing_doc_id)
                return {
                    "is_duplicate": True,
                    "existing_document_id": existing_doc_id,
                    "existing_filename": metadata.get('filename') if metadata else None,
                    "uploaded_at": metadata.get('uploaded_at').isoformat() if metadata and metadata.get('uploaded_at') else None,
                    "content_hash": doc_dedup_service.get_content_hash(content)[:12] + "..."
                }
            else:
                return {
                    "is_duplicate": False,
                    "content_hash": doc_dedup_service.get_content_hash(content)[:12] + "..."
                }
                
        except Exception as e:
            logger.error(f"Duplicate check failed: {e}")
            return {
                "is_duplicate": False,
                "error": f"Duplicate check failed: {str(e)}"
            }


# NEW: Document Registration Tool
class DocumentRegistrationTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "register_document",
            "Register a new document in the deduplication system.",
            '{"content": "bytes", "filename": "str", "document_id": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        content = params.get("content")
        filename = params.get("filename", "unknown")
        document_id = params.get("document_id")
        
        if not content or not document_id:
            return {
                "success": False,
                "error": "Content and document_id are required for registration"
            }
        
        try:
            # Convert content to bytes if it's a string
            if isinstance(content, str):
                content = content.encode('utf-8')
            
            doc_dedup_service.register_document(content, filename, document_id)
            
            return {
                "success": True,
                "document_id": document_id,
                "filename": filename,
                "content_hash": doc_dedup_service.get_content_hash(content)[:12] + "...",
                "registered_at": datetime.utcnow().isoformat()
            }
                
        except Exception as e:
            logger.error(f"Document registration failed: {e}")
            return {
                "success": False,
                "error": f"Document registration failed: {str(e)}"
            }


class CustomAsyncAgentExecutor:
    def __init__(self, llm: ChatGoogleGenerativeAI, tools: List[AsyncAgentTool]):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.max_iterations = 6
        self.analyzed_docs = {}
        self.analysis_expiry = timedelta(hours=1)
        self.planning_prompt = ChatPromptTemplate.from_template("""
You are a planning agent that outputs a JSON array of tool calls only. Analyze the user request and create a logical sequence of tool calls if required. 

Available tools:
{tools}

User request: {user_input}
Context (document_id): {context}
Language Context: Input={input_lang}, Output={output_lang}

Tool Selection Rules:
1. No context → "general_chat"
2. If context has document_id AND this is the first document analysis request OR the user explicitly requests a full or detailed document analysis (e.g., "detailed analysis", "full review", "comprehensive summary") → "document_analysis"
3. If context has document_id AND the user asks for shorter summaries, overviews, or specific questions about the document → "rag_chat"
4. If context has document_id AND user has multiple questions → "batch_questions"
5. Translation → "translate_text"
6. Document deduplication → "check_document_duplicate" or "register_document"
7. Other tools: "generate_document", "get_document_info", "get_available_templates", "get_supported_languages", "get_system_status"

**MULTI-STEP PROCESSING**: For queries like "summarize and translate", create multiple tool calls:
- First: document analysis (if no previous analysis exists) OR rag_chat (for subsequent queries or short summaries on the same document) (for content)
- Then: translate_text (for translation)

**TRANSLATION VALIDATION**: When planning translation, ensure quality by:
- Checking for garbage patterns in results
- Auto-fallback to Gemini if Argos translation produces garbage
- Return original text with note if both fail

Examples:
- No context: [{{"tool":"general_chat","params":{{"user_question":"What is IPC 420"}}}}]
- Specific Q with doc: [{{"tool":"rag_chat","params":{{"document_id":"1234","question":"What does this document say about X?"}}}}]
- Analysis with doc: [{{"tool":"document_analysis","params":{{"document_id":"1234"}}}}]
- Check duplicate: [{{"tool":"check_document_duplicate","params":{{"content":"document_content","filename":"doc.pdf"}}}}]
- Register doc: [{{"tool":"register_document","params":{{"content":"document_content","filename":"doc.pdf","document_id":"1234"}}}}]
- Summarize + translate: [{{"tool":"document_analysis","params":{{"document_id":"1234"}}}}, {{ "tool":"translate_text","params":{{"text":"RESULT_FROM_PREVIOUS","source_lang":"en","target_lang":"hi"}}}}]

Respond now:
""")
        self.integration_prompt = ChatPromptTemplate.from_template("""
You are 'Nyay Mitra', an expert legal AI assistant from India. You have access to the following tool results:
User Request: {user_input}
Target Output Language: {output_lang}
Tool Results:
{tool_results}
 
CRITICAL RULES:
1. If a RAG tool provided sources and content, use that content to answer the user's question - DO NOT ignore the sources
2. If the RAG tool answer seems generic or unhelpful, focus on the sources provided to create your response
3. If a translation was performed, present the translated version as per the user's request
4. ONLY use information from the tool results - DO NOT add external information
5. If no useful tool results are available, respond with "I don't have enough information to answer that."
6. When sources are provided, create a coherent response based on that source content
7. TRANSLATION QUALITY CHECK: If translation result contains patterns like "A person who is a person", "To make a good way", excessive asterisks, or meaningless repetition, ignore the translation and use the original text instead
8. If deduplication results are provided, clearly inform about duplicate status and existing document references

Synthesize the tool results into a clear, well-formatted response. Preserve all legal information while improving readability.
""")
        
    # ----------------------- Document Analysis Tracking -----------------------
    def should_analyze_document(self, doc_id: str, version: int = None) -> bool:
        """Determine if the document needs analysis."""
        info = self.analyzed_docs.get(doc_id)
        if not info:
            return True
        if version is not None and info.get("version") != version:
            return True
        if datetime.utcnow() - info["timestamp"] > self.analysis_expiry:
            return True
        return False

    def record_document_analysis(self, doc_id: str, version: int = None):
        """Mark a document as analyzed."""
        self.analyzed_docs[doc_id] = {"timestamp": datetime.utcnow(), "version": version}

    def invalidate_document_analysis(self, doc_id: str):
        """Invalidate a previously analyzed document."""
        if doc_id in self.analyzed_docs:
            del self.analyzed_docs[doc_id]
            logger.info(f"Invalidated analysis cache for document {doc_id}")
    # --------------------------------------------------------------------------

    # NEW: Document Deduplication Integration Methods
    def check_document_for_duplicates(self, content: bytes, filename: str) -> Optional[str]:
        """Check if document is a duplicate and return existing document ID if found."""
        return doc_dedup_service.check_duplicate(content, filename)

    def register_new_document(self, content: bytes, filename: str, document_id: str):
        """Register a new document in the deduplication system."""
        doc_dedup_service.register_document(content, filename, document_id)
        logger.info(f"Registered new document {document_id} in deduplication system")

    def get_deduplication_stats(self) -> Dict[str, int]:
        """Get current deduplication statistics."""
        return {
            "total_documents": len(doc_dedup_service.document_metadata),
            "unique_hashes": len(doc_dedup_service.document_hashes)
        }
    # --------------------------------------------------------------------------

    def _is_translation_garbage_at_integration(self, text: str) -> bool:
        """Quick garbage detection at integration level."""
        if not text:
            return False
            
        garbage_indicators = [
            r'A person who is a person',
            r'A person who has been a very important, but is a very important',
            r'a small, a small, a small',
            r'To make a (?:good way|word|price)',
            r'\*{20,}',  # 20+ asterisks
            r'_{20,}',   # 20+ underscores
            r'Affected by the scent of abbey',
            r'\[+\]\s*\[+\]',  # Repeated [+] patterns
        ]
        
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in garbage_indicators)

    async def _gemini_integration_fallback(self, text: str, src: str, tgt: str) -> str:
        """Gemini fallback at integration level."""
        try:
            lang_names = {'en': 'English', 'hi': 'Hindi', 'es': 'Spanish', 'fr': 'French', 'bn': 'Bengali', 'ur': 'Urdu'}
            src_name = lang_names.get(src, src.upper())
            tgt_name = lang_names.get(tgt, tgt.upper())
            
            prompt = f"Translate this text from {src_name} to {tgt_name}. Return only the translated text:\n\n{text}"
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            
            if response and response.content:
                return response.content.strip()
            return None
        except Exception as e:
            logger.error(f"Integration-level Gemini fallback failed: {e}")
            return None
    
    def _extract_content_for_chaining(self, result_data: Dict) -> str:
        """Extract the right content for chaining to next tool."""
        result = result_data["result"]
        tool_name = result_data["tool"]
        
        if tool_name == "rag_chat":
            if isinstance(result, dict):
                answer = result.get("answer", "")
                sources = result.get("sources", "")
                
                # CRITICAL FIX: Only use sources as fallback when answer is truly generic
                # If RAG returned a valid summary, always use the answer, never the sources
                generic_indicators = [
                    "please provide me with the document",
                    "i need the text",
                    "you would like me to summarize", 
                    "provide me with the document"
                ]
                
                # More precise check - only trigger fallback for exact generic phrases
                is_truly_generic = any(indicator in answer.lower() for indicator in generic_indicators)
                
                if is_truly_generic and sources and len(answer.split()) < 15:
                    logger.info("RAG answer is truly generic (requesting document), using sources for chaining")
                    # Clean up the source format for better translation
                    source_content = re.sub(r'Source \d+:\s*', '', sources)
                    source_content = re.sub(r'\n---\n', ' ', source_content)
                    source_content = re.sub(r'\.{3,}', '', source_content)  # Remove truncation dots
                    return source_content.strip()
                
                # DEFAULT: Always use the answer field for valid summaries
                logger.info(f"Using RAG answer for chaining: {answer[:100]}...")
                return answer
            return str(result)
        
        elif tool_name == "document_analysis":
            # CRITICAL FIX: Use summary block instead of entire analysis for chaining
            return self.extract_summary_block(str(result))
        
        else:
            if isinstance(result, dict) and "answer" in result:
                return result["answer"]
            return str(result)

    def _create_summary_from_sources(self, sources: str, user_request: str) -> str:
        """Create a direct summary from source content when RAG answer fails."""
        # Clean up sources format
        cleaned_sources = re.sub(r'Source \d+:\s*', '', sources)
        cleaned_sources = re.sub(r'\n---\n', '\n\n', cleaned_sources)
        cleaned_sources = re.sub(r'\.{3,}', '', cleaned_sources)  # Remove truncation indicators
        
        content = cleaned_sources.strip()
        
        # Try to identify document type and create appropriate summary
        if "statement of facts" in content.lower():
            return f"**Document Summary:**\n\nThis appears to be a legal Statement of Facts document with the following key information:\n\n{content}"
        elif "petitioner" in content.lower() and "respondent" in content.lower():
            return f"**Legal Case Summary:**\n\nThis document outlines a legal case with the following details:\n\n{content}"
        elif "contract" in content.lower():
            return f"**Contract-Related Document Summary:**\n\nThis document contains contract-related information:\n\n{content}"
        else:
            return f"**Document Summary:**\n\n{content}"

    def extract_summary_block(self, text: str) -> str:
        """Extract summary block from document analysis result."""
        if not text:
            return text
            
        # Try to extract just the summary section if it exists
        summary_match = re.search(r'(?i)(summary|overview)[\s:]*\n*(.*?)(?=\n\n[A-Z][A-Za-z\s]*:|$)', text, re.DOTALL)
        if summary_match:
            return summary_match.group(2).strip()
        
        # If no clear summary section, return first portion
        return text[:2000] if len(text) > 2000 else text
        
    async def execute(self, user_input: str, context: str = "", input_lang: str = "en", output_lang: str = "en") -> Dict[str, Any]:
        tools_desc = "\n".join(f"- {n}: {t.description}" for n, t in self.tools.items())
        formatted_messages = self.planning_prompt.format_messages(
            tools=tools_desc,
            user_input=user_input,
            context=context or "EMPTY",
            input_lang=input_lang,
            output_lang=output_lang,
            max_iter=self.max_iterations,
        )
        logger.info(f"Sending planning prompt: {formatted_messages}")

        try:
            plan = await asyncio.wait_for(self.llm.ainvoke(formatted_messages), timeout=30)
        except asyncio.TimeoutError:
            logger.error("Planning prompt timed out.")
            return {"response": "Planning failed due to timeout.", "tools_used": [], "intermediate_steps": [], "raw_results": [], "translation_performed": False, "processing_language": input_lang}
        except Exception as e:
            logger.error(f"Planning prompt failed: {e}")
            return {"response": "Planning failed due to an error.", "tools_used": [], "intermediate_steps": [], "raw_results": [], "translation_performed": False, "processing_language": input_lang}

        raw_content = plan.content.strip()
        logger.info(f"Received planning response: {raw_content[:200]}...")

        # Extract JSON plan
        json_text = raw_content
        match = re.search(r"```json\s*(.*?)\s*```", raw_content, re.DOTALL | re.IGNORECASE)
        if match:
            json_text = match.group(1)
            logger.info("Extracted JSON from markdown fences in planner output.")

        try:
            calls = json.loads(json_text)
            if not isinstance(calls, list):
                raise ValueError("Planning output JSON is not a list")
        except Exception as e:
            logger.warning(f"Plan parse failed: {e}. Falling back to general_chat")
            calls = [{"tool": "general_chat", "params": {"user_question": user_input}}]

        # FORCE first call to document_analysis if context exists
        if context and calls:
            first_call = calls[0]
            doc_version = first_call.get("params", {}).get("version")
            if first_call.get("tool") in ["rag_chat", "batch_questions"] and self.should_analyze_document(context, version=doc_version):
                logger.info(f"Forcing first call to 'document_analysis' for new document {context}")
                first_call["tool"] = "document_analysis"
                first_call["params"] = {"document_id": context}
                self.record_document_analysis(context, version=doc_version)

        results, used, intermediate = [], [], []
        translation_performed = False

        for call in calls[: self.max_iterations]:
            name = call.get("tool")
            params = call.get("params", {})
            tool = self.tools.get(name)
            if not tool:
                logger.error(f"Unknown tool: {name}")
                continue

            # Chain previous content
            if params.get("text") == "RESULT_FROM_PREVIOUS" and results:
                params["text"] = self._extract_content_for_chaining(results[-1])
                logger.info(f"Chaining content to {name}: {params['text'][:100]}...")

            try:
                # Use timeout for async tool execution
                res = await asyncio.wait_for(tool.execute(params), timeout=90)
                
                # RESTORE: Auto-enqueue translation after document_analysis if output_lang != "en"
                if name == "document_analysis" and output_lang != "en":
                    # Check if translation is not already planned to avoid duplicates
                    if not any(c.get("tool") == "translate_text" for c in calls):
                        summary_text = self.extract_summary_block(res)[:2000]  # limit length
                        calls.append({
                            "tool":"translate_text",
                            "params": {
                                "text": summary_text,
                                "source_lang": "en",
                                "target_lang": output_lang
                            }
                        })
                        logger.info(f"Auto-enqueued translation for document_analysis result")
                    else:
                        logger.info("Translation already planned, skipping auto-enqueue for document_analysis")
                
                # RESTORE: Auto-enqueue translation after rag_chat if needed
                if name == "rag_chat" and isinstance(res, dict) and output_lang != "en":
                    # Check if translation is not already planned to avoid duplicates
                    if not any(c.get("tool") == "translate_text" for c in calls):
                        content_to_translate = self._extract_content_for_chaining({"tool": "rag_chat", "result": res})
                        calls.append({
                            "tool": "translate_text",
                            "params": {
                                "text": content_to_translate,
                                "source_lang": "en",
                                "target_lang": output_lang
                            }
                        })
                        logger.info(f"Auto-enqueued translation for rag_chat result")
                    else:
                        logger.info("Translation already planned, skipping auto-enqueue for rag_chat")

                if name == "translate_text":
                    translation_performed = True

            except asyncio.TimeoutError:
                logger.error(f"Tool {name} timed out for params: {params}")
                res = f"Error: Tool {name} timed out."
            except Exception as e:
                logger.error(f"Tool {name} failed: {e}")
                res = f"Error executing {name}: {e}"

            results.append({"tool": name, "result": res})
            used.append(name)
            intermediate.append({"tool": name, "params": params, "result": res})

        # Enhanced integration with translation validation
        final_resp = await self._integrate_results_with_enhanced_validation(user_input, results, output_lang)

        # Auto-translate if needed
        if not translation_performed and input_lang != output_lang and output_lang != "en":
            try:
                if input_lang in _INSTALLED_LANGUAGES and output_lang in _INSTALLED_LANGUAGES:
                    logger.info(f"Auto-translating final response from {input_lang} to {output_lang}")
                    translated_resp = await asyncio.get_event_loop().run_in_executor(
                        None, translate_text, final_resp, input_lang, output_lang
                    )
                    if not translated_resp.startswith("Error:"):
                        final_resp = translated_resp
                        translation_performed = True
                        used.append("translate_text")
            except Exception as e:
                logger.warning(f"Auto-translation failed: {e}")

        # Add disclaimer if relevant
        if any(t in ["document_analysis", "rag_chat", "batch_questions"] for t in used):
            final_resp += (
                "\n\n*This information is for educational purposes only. "
                "Please consult a qualified legal professional.*"
            )

        # Log fallback usage - only for critical errors, not harmless ones
        critical_errors = [r for r in results if isinstance(r.get("result", ""), str) and 
                          any(err in r["result"] for err in ["timed out", "Planning failed", "Document ID is required"])]
        if critical_errors:
            logger.info(f"Critical errors triggered fallback for user_input={user_input[:50]}: {[r['result'][:100] for r in critical_errors]}")

        return {
            "response": final_resp,
            "tools_used": used,
            "intermediate_steps": intermediate,
            "raw_results": results,
            "translation_performed": translation_performed,
            "processing_language": input_lang
        }

    async def _integrate_results_with_enhanced_validation(self, user_input: str, results: List[Dict], output_lang: str) -> str:
        """Enhanced integration with translation validation and fallback logic."""
        if not results:
            return "No results were generated."
        
        # Check for critical errors first
        error_results = [r for r in results if isinstance(r["result"], str) and r["result"].startswith("Error:")]
        if error_results:
            return f"Errors occurred: {'; '.join([r['result'] for r in error_results])}"
        
        # NEW: Check for garbage translations in results and attempt fallback
        for i, result in enumerate(results):
            if result["tool"] == "translate_text":
                translated_text = result["result"]
                if self._is_translation_garbage_at_integration(translated_text):
                    logger.warning(f"Garbage translation detected at integration level")
                    
                    # Attempt to find original text for retranslation
                    original_text = self._extract_original_text_for_retranslation(results, i)
                    if original_text:
                        gemini_translation = await self._gemini_integration_fallback(original_text, "en", output_lang)
                        if gemini_translation and not self._is_translation_garbage_at_integration(gemini_translation):
                            result["result"] = gemini_translation
                            logger.info("Successfully replaced garbage translation with Gemini fallback")
                        else:
                            result["result"] = f"{original_text}\n\n[Note: Translation failed, showing original text]"
                            logger.info("Gemini fallback also failed, returning original text")
        
        # Special handling for single RAG result - be more conservative
        if len(results) == 1 and results[0]["tool"] == "rag_chat":
            result = results[0]["result"]
            if isinstance(result, dict):
                answer = result.get("answer", "")
                sources = result.get("sources", "")
                
                # CRITICAL: Only use sources fallback for truly generic responses
                # Be very specific about what constitutes "generic"
                truly_generic_phrases = [
                    "please provide me with the document",
                    "i need the text of the document", 
                    "you would like me to summarize"
                ]
                
                is_truly_generic = any(phrase in answer.lower() for phrase in truly_generic_phrases)
                is_very_short = len(answer.split()) < 15  # Less than 15 words
                
                if is_truly_generic and is_very_short and sources:
                    logger.info("Using sources instead of truly generic RAG answer for integration")
                    return self._create_summary_from_sources(sources, user_input)
                
                # DEFAULT: Use the RAG answer as-is for any substantial response
                if answer:
                    logger.info("Using RAG answer directly for integration")
                    return answer
        
        # Handle deduplication results specially
        dedup_results = [r for r in results if r["tool"] in ["check_document_duplicate", "register_document"]]
        if dedup_results:
            return self._format_deduplication_response(dedup_results, user_input)
        
        # Normal integration via LLM
        tool_text = "\n---\n".join([
            f"Tool: {r['tool']}\nResult: {r['result']}" 
            for r in results
        ])
        
        try:
            integration_messages = self.integration_prompt.format_messages(
                user_input=user_input,
                output_lang=output_lang,
                tool_results=tool_text
            )
            
            integration_response = await self.llm.ainvoke(integration_messages)
            
            if integration_response and integration_response.content:
                integrated = integration_response.content.strip()
                
                # Validate the integration - if it's still generic despite good sources, use fallback
                if any(indicator in integrated.lower() for indicator in ["please provide", "i need", "you would like me to"]):
                    logger.warning("Integration still produced generic response, using fallback")
                    return self._fallback_integration(results)
                
                return integrated
            else:
                return self._fallback_integration(results)
                
        except Exception as e:
            logger.error(f"Integration failed: {e}")
            return self._fallback_integration(results)

    def _format_deduplication_response(self, dedup_results: List[Dict], user_input: str) -> str:
        """Format deduplication results into a user-friendly response."""
        response_parts = []
        
        for result in dedup_results:
            tool_name = result["tool"]
            result_data = result["result"]
            
            if tool_name == "check_document_duplicate":
                if isinstance(result_data, dict):
                    if result_data.get("is_duplicate"):
                        response_parts.append(
                            f"**Duplicate Document Detected**\n\n"
                            f"This document already exists in the system:\n"
                            f"- Existing Document ID: {result_data.get('existing_document_id')}\n"
                            f"- Original Filename: {result_data.get('existing_filename', 'Unknown')}\n"
                            f"- Uploaded: {result_data.get('uploaded_at', 'Unknown date')}\n"
                            f"- Content Hash: {result_data.get('content_hash', 'N/A')}"
                        )
                    else:
                        response_parts.append(
                            f"**No Duplicate Found**\n\n"
                            f"This is a unique document that hasn't been uploaded before.\n"
                            f"Content Hash: {result_data.get('content_hash', 'N/A')}"
                        )
                else:
                    response_parts.append(f"Duplicate check result: {result_data}")
                    
            elif tool_name == "register_document":
                if isinstance(result_data, dict):
                    if result_data.get("success"):
                        response_parts.append(
                            f"**Document Successfully Registered**\n\n"
                            f"- Document ID: {result_data.get('document_id')}\n"
                            f"- Filename: {result_data.get('filename')}\n"
                            f"- Content Hash: {result_data.get('content_hash')}\n"
                            f"- Registered: {result_data.get('registered_at', 'Just now')}"
                        )
                    else:
                        response_parts.append(
                            f"**Document Registration Failed**\n\n"
                            f"Error: {result_data.get('error', 'Unknown error occurred')}"
                        )
                else:
                    response_parts.append(f"Registration result: {result_data}")
        
        return "\n\n".join(response_parts) if response_parts else "No deduplication results available."

    def _extract_original_text_for_retranslation(self, results: List[Dict], translation_index: int) -> str:
        """Extract the original text that was supposed to be translated."""
        if translation_index > 0:
            # Look at the previous result to find the original content
            previous_result = results[translation_index - 1]
            if previous_result["tool"] == "document_analysis":
                return self.extract_summary_block(str(previous_result["result"]))
            elif previous_result["tool"] == "rag_chat":
                if isinstance(previous_result["result"], dict):
                    return previous_result["result"].get("answer", "")
            return str(previous_result["result"])
        return None

    async def _integrate_results_with_fallback(self, user_input: str, results: List[Dict], output_lang: str) -> str:
        """Legacy method - redirects to enhanced validation."""
        return await self._integrate_results_with_enhanced_validation(user_input, results, output_lang)

    def _fallback_integration(self, results: List[Dict]) -> str:
        """Enhanced fallback when integration fails."""
        if len(results) == 1:
            result = results[0]["result"]
            tool_name = results[0]["tool"]
            
            if tool_name == "rag_chat" and isinstance(result, dict):
                sources = result.get("sources", "")
                answer = result.get("answer", "")
                
                # Use sources if answer is problematic
                generic_indicators = ["please provide", "i need", "you would like me to"]
                if any(indicator in answer.lower() for indicator in generic_indicators) and sources:
                    return self._create_summary_from_sources(sources, "summary request")
                elif answer:
                    return answer
                else:
                    return str(result)
            
            # Handle deduplication results in fallback
            elif tool_name in ["check_document_duplicate", "register_document"]:
                return self._format_deduplication_response([results[0]], "deduplication request")
            
            return str(result)
        
        # Multiple results - format them nicely
        formatted_results = []
        for r in results:
            tool_display = r['tool'].replace('_', ' ').title()
            if isinstance(r["result"], dict) and "answer" in r["result"]:
                formatted_results.append(f"**{tool_display}:**\n{r['result']['answer']}")
            else:
                formatted_results.append(f"**{tool_display}:**\n{r['result']}")
        
        return "\n\n".join(formatted_results)

    def _fallback(self, results: List[Dict[str, Any]]) -> str:
        """Simple fallback method (kept for compatibility)."""
        return self._fallback_integration(results)


class AgentService:
    def __init__(self):
        self.llm: Optional[ChatGoogleGenerativeAI] = None
        self.executor: Optional[CustomAsyncAgentExecutor] = None
        self.initialized = False

    async def initialize(self):
        if self.initialized:
            return
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.2,
            max_tokens=4096,
            google_api_key=settings.GEMINI_API_KEY
        )
        tools = [
            GeneralChatTool(),
            DocumentAnalysisTool(),
            RagChatTool(),
            BatchQuestionsTool(),
            TranslateTool(llm=self.llm),  # PASS LLM INSTANCE
            GenerateDocumentTool(),
            DocumentInfoTool(),
            GetTemplatesTool(),
            GetLanguagesTool(),
            GetStatusTool(),
            # NEW: Add deduplication tools
            DocumentDeduplicationTool(),
            DocumentRegistrationTool()
        ]
        self.executor = CustomAsyncAgentExecutor(self.llm, tools)
        self.initialized = True

    async def invoke(self, message: str, document_id: Optional[str] = None, 
                    session_id: Optional[str] = None, input_language: Optional[str] = None, 
                    output_language: Optional[str] = None, reset_caches: bool = False):
        if not self.initialized:
            await self.initialize()

        # Add cache reset option for debugging
        if reset_caches:
            logger.info("Resetting caches due to reset_caches=True")
            if hasattr(self.executor, 'analyzed_docs'):
                self.executor.analyzed_docs.clear()
            self.reset_translation_service()
            # NEW: Reset deduplication cache
            self.reset_deduplication_service()

        clean_context = ""
        if document_id and isinstance(document_id, str) and document_id.strip():
            clean_context = document_id.strip()
        
        # Handle language parameters - default to English if not provided
        input_lang = input_language or "en"
        output_lang = output_language or "en"
        
        # Translate input message to English for better processing if needed
        processed_message = message
        if input_lang != "en" and input_lang in _INSTALLED_LANGUAGES:
            try:
                logger.info(f"Translating input from {input_lang} to English for processing")
                translated_message = await asyncio.get_event_loop().run_in_executor(
                    None, translate_text, message, input_lang, "en"
                )
                if not translated_message.startswith("Error:"):
                    processed_message = translated_message
                    logger.info("Input successfully translated to English for processing")
            except Exception as e:
                logger.warning(f"Input translation failed, using original: {e}")
            
        result = await self.executor.execute(
            processed_message, 
            context=clean_context, 
            input_lang=input_lang, 
            output_lang=output_lang
        )
        result["session_id"] = session_id or result.get("session_id") or str(uuid.uuid4())
        return result

    def reset_translation_service(self):
        """Reset translation service cache - useful for debugging translation issues."""
        try:
            # Reset TranslateTool failures if it exists
            for tool in self.executor.tools.values() if self.executor else []:
                if hasattr(tool, '_translation_failures'):
                    tool._translation_failures.clear()
                    logger.info("Translation tool cache reset successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to reset translation service: {e}")
            return False

    # NEW: Document Deduplication Service Methods
    def reset_deduplication_service(self):
        """Reset document deduplication cache - useful for debugging or cleanup."""
        try:
            doc_dedup_service.clear_cache()
            logger.info("Document deduplication service cache reset successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to reset deduplication service: {e}")
            return False

    def check_document_duplicate(self, content: bytes, filename: str) -> Optional[str]:
        """Check if a document is a duplicate. Returns existing document_id if duplicate found."""
        try:
            return doc_dedup_service.check_duplicate(content, filename)
        except Exception as e:
            logger.error(f"Failed to check document duplicate: {e}")
            return None

    def register_document(self, content: bytes, filename: str, document_id: str) -> bool:
        """Register a new document in the deduplication system."""
        try:
            doc_dedup_service.register_document(content, filename, document_id)
            return True
        except Exception as e:
            logger.error(f"Failed to register document: {e}")
            return False

    def get_deduplication_stats(self) -> Dict[str, Any]:
        """Get current deduplication service statistics."""
        return {
            "total_documents": len(doc_dedup_service.document_metadata),
            "unique_hashes": len(doc_dedup_service.document_hashes),
            "service_active": True
        }

    def get_document_metadata(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific document."""
        return doc_dedup_service.get_document_metadata(document_id)

    def remove_document_from_dedup_cache(self, document_id: str) -> bool:
        """Remove a document from the deduplication cache."""
        try:
            doc_dedup_service.remove_document(document_id)
            return True
        except Exception as e:
            logger.error(f"Failed to remove document from dedup cache: {e}")
            return False
    # END NEW METHODS

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "name": "Nyay Mitra",
            "version": "2.0.0",
            "model": "gemini-2.0-flash",
            "tools": [
                {"name": t.name, "description": t.description, "params": t.parameter_schema}
                for t in self.executor.tools.values()
            ] if self.executor else [],
            "max_iterations": self.executor.max_iterations if self.executor else 6,
            "supported_languages": list(_INSTALLED_LANGUAGES.keys()),
            "disclaimer": "This is an AI assistant for educational purposes only. Consult a qualified legal professional.",
            # NEW: Include deduplication capabilities
            "deduplication_enabled": True,
            "deduplication_stats": self.get_deduplication_stats()
        }


enhanced_agent_service = AgentService()

# import asyncio
# import json
# import uuid
# from typing import Any, Dict, List, Optional
# from pathlib import Path
# import re
# from datetime import datetime, timedelta
# import logging

# logger = logging.getLogger(__name__)

# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.messages import HumanMessage
# from langchain_google_genai import ChatGoogleGenerativeAI

# from services.chatbot_service import get_chatbot_response
# from services.rag_service import rag_service
# from services.translate_service import translate_text, _INSTALLED_LANGUAGES
# from services.docgen_service import generate_document
# from utils.logger import logger
# from utils.config import settings


# class AsyncAgentTool:
#     def __init__(self, name: str, description: str, parameter_schema: str = "{}"):
#         self.name = name
#         self.description = description
#         self.parameter_schema = parameter_schema

#     async def execute(self, params: Dict[str, Any]) -> Any:
#         raise NotImplementedError


# class GeneralChatTool(AsyncAgentTool):
#     def __init__(self):
#         super().__init__(
#             "general_chat",
#             "Answer general questions as a Legal AI assistant.",
#             '{"user_question": "str"}'
#         )

#     async def execute(self, params: Dict[str, Any]) -> str:
#         prompt = params.get("user_question", "").strip()
#         if not prompt:
#             return "Error: Please provide a question."
#         return await get_chatbot_response(prompt)


# class DocumentAnalysisTool(AsyncAgentTool):
#     def __init__(self):
#         super().__init__(
#             "document_analysis",
#             "Get analysis for a document.",
#             '{"document_id": "str"}'
#         )

#     async def execute(self, params: Dict[str, Any]) -> str:
#         doc_id = params.get("document_id", "").strip() if params.get("document_id") else ""
#         if not doc_id:
#             return "Error: Document ID is required for document analysis."
#         return await rag_service.get_suggestions_for_document(doc_id)


# class RagChatTool(AsyncAgentTool):
#     def __init__(self):
#         super().__init__(
#             "rag_chat",
#             "Answer questions about a document.",
#             '{"document_id": "str", "question": "str"}'
#         )

#     async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
#         doc_id = params.get("document_id")
#         question = params.get("question", "").strip() if params.get("question") else ""
        
#         # Handle None or empty document_id
#         if not doc_id or (isinstance(doc_id, str) and not doc_id.strip()):
#             return {
#                 "answer": "Error: Document ID is required to answer questions about a document.",
#                 "sources": "",
#                 "status": "error"
#             }
        
#         doc_id = doc_id.strip() if isinstance(doc_id, str) else str(doc_id)
        
#         if not question:
#             return {
#                 "answer": "Error: Question is required.",
#                 "sources": "",
#                 "status": "error"
#             }
            
#         # Warm-up RAG index for the first query
#         try:
#             await rag_service.answer_query(" ", doc_id)
#         except Exception as e:
#             logger.warning(f"RAG warm-up query failed: {e}")
    
#         return await rag_service.answer_query(question, doc_id)


# class BatchQuestionsTool(AsyncAgentTool):
#     def __init__(self):
#         super().__init__(
#             "batch_questions",
#             "Answer multiple questions about a document.",
#             '{"document_id": "str", "questions": ["str", ...]}'
#         )

#     async def execute(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
#         doc_id = params.get("document_id")
#         questions = params.get("questions", [])
        
#         # Handle None or empty document_id
#         if not doc_id or (isinstance(doc_id, str) and not doc_id.strip()):
#             return [{
#                 "question": "",
#                 "answer": "Error: Document ID is required to answer questions about a document.",
#                 "status": "error",
#                 "sources": ""
#             }]
        
#         doc_id = doc_id.strip() if isinstance(doc_id, str) else str(doc_id)
        
#         if not isinstance(questions, list) or not questions:
#             return [{
#                 "question": "",
#                 "answer": "Error: Questions are required.",
#                 "status": "error",
#                 "sources": ""
#             }]
            
#         results: List[Dict[str, Any]] = []
#         for q in questions:
#             res = await rag_service.answer_query(q, doc_id)
#             if isinstance(res, dict):
#                 results.append({
#                     "question": q,
#                     "answer": res.get("answer", ""),
#                     "status": res.get("status", ""),
#                     "sources": res.get("sources", "")
#                 })
#             else:
#                 results.append({
#                     "question": q,
#                     "answer": str(res),
#                     "status": "success",
#                     "sources": ""
#                 })
#         return results


# class TranslateTool(AsyncAgentTool):
#     def __init__(self, llm=None):
#         super().__init__(
#             "translate_text",
#             "Translate text between languages.",
#             '{"text": "str", "source_lang": "str", "target_lang": "str"}'
#         )
#         self.llm = llm
#         # Add failure tracking to prevent repeated bad translations
#         self._translation_failures = {}
#         self._max_failures_per_content = 2

#     def _clean_text_for_translation(self, text: str) -> str:
#         """Enhanced cleaning to preserve content integrity while removing problematic patterns."""
#         # Only remove excessive whitespace and normalize line breaks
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
#         if '�' in translated or '\ufffd' in translated:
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

#     def _create_failure_key(self, text: str, src: str, tgt: str) -> str:
#         """Create a key for tracking translation failures."""
#         # Use first 100 chars hash to identify similar content
#         content_hash = hash(text[:100])
#         return f"{content_hash}_{src}_{tgt}"

#     def _should_skip_translation(self, failure_key: str) -> bool:
#         """Check if we should skip translation due to repeated failures."""
#         failures = self._translation_failures.get(failure_key, 0)
#         return failures >= self._max_failures_per_content

#     def _record_translation_failure(self, failure_key: str):
#         """Record a translation failure."""
#         self._translation_failures[failure_key] = self._translation_failures.get(failure_key, 0) + 1
#         logger.warning(f"Translation failure recorded for key {failure_key}, total failures: {self._translation_failures[failure_key]}")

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
#                 result = await asyncio.get_event_loop().run_in_executor(
#                     None, translate_text, clean_text, src, tgt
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

#     async def execute(self, params: Dict[str, Any]) -> str:
#         text = params.get("text", "")
#         src = params.get("source_lang", "en")
#         tgt = params.get("target_lang", "")
        
#         if not text or not src or not tgt:
#             return "Error: text, source_lang, and target_lang are required."
        
#         if src == tgt:
#             return text
            
#         logger.info(f"Translating {len(text)} chars from {src} to {tgt}")
        
#         # Create failure tracking key
#         failure_key = self._create_failure_key(text, src, tgt)
        
#         # Check if we should skip this translation due to repeated failures
#         if self._should_skip_translation(failure_key):
#             logger.warning(f"Skipping translation due to {self._translation_failures[failure_key]} previous failures")
#             return f"{text}\n\n[Note: Translation skipped due to repeated failures - showing original text]"
        
#         try:
#             # Smart content handling based on size with retry logic
#             if len(text) <= 800:
#                 # Small content - direct translation with retry
#                 logger.info("Using direct translation with retry for small content")
#                 result = await self._attempt_translation_with_retry(text, src, tgt)
                
#                 if result is None:
#                     # Translation failed after retries
#                     self._record_translation_failure(failure_key)
#                     return f"{text}\n\n[Note: Translation failed after multiple attempts, showing original text]"
                
#                 logger.info("Direct translation completed successfully")
#                 return result
            
#             elif len(text) <= 2500:
#                 # Medium content - efficient paragraph chunking with retry
#                 logger.info("Using paragraph-based chunking with retry for medium content")
#                 result = await self._translate_medium_text_with_retry(text, src, tgt)
                
#                 if result is None:
#                     self._record_translation_failure(failure_key)
#                     return f"{text}\n\n[Note: Translation failed after multiple attempts, showing original text]"
                    
#                 return result
            
#             else:
#                 # Large content - condense first, then translate with retry
#                 logger.info(f"Using condensation with retry for large content ({len(text)} chars)")
#                 condensed_text = self._condense_for_translation(text)
                
#                 result = await self._attempt_translation_with_retry(condensed_text, src, tgt)
                
#                 if result is None:
#                     self._record_translation_failure(failure_key)
#                     return f"{condensed_text}\n\n[Note: Translation failed after multiple attempts, showing condensed original]"
                
#                 # Add note about condensation
#                 result = f"{result}\n\n[Note: Condensed summary translated to {tgt.upper()}]"
#                 logger.info("Condensed translation completed successfully")
#                 return result
                
#         except Exception as e:
#             logger.error(f"Translation failed with exception: {e}")
#             self._record_translation_failure(failure_key)
#             return f"{text}\n\n[Note: Translation error occurred, showing original text]"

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
    

# class GenerateDocumentTool(AsyncAgentTool):
#     def __init__(self):
#         super().__init__(
#             "generate_document",
#             "Generate a document from a template.",
#             '{"template_name": "str", "template_data": "dict"}'
#         )

#     async def execute(self, params: Dict[str, Any]) -> str:
#         tpl = params.get("template_name", "").strip()
#         data = params.get("template_data", {})
#         if not tpl:
#             return "Error: template_name is required."
#         return await generate_document(tpl, data)


# class DocumentInfoTool(AsyncAgentTool):
#     def __init__(self):
#         super().__init__(
#             "get_document_info",
#             "Get document metadata.",
#             '{"document_id": "str"}'
#         )

#     async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
#         doc_id = params.get("document_id", "").strip() if params.get("document_id") else ""
#         return {
#             "document_id": doc_id,
#             "chunk_count": rag_service._get_document_chunk_count(doc_id),
#             **rag_service.get_indexing_status()
#         }


# class GetTemplatesTool(AsyncAgentTool):
#     def __init__(self):
#         super().__init__(
#             "get_available_templates",
#             "List template files.",
#             "{}"
#         )

#     async def execute(self, params: Dict[str, Any]) -> List[str]:
#         tpl_dir = Path(__file__).parent.parent / "templates"
#         if not tpl_dir.exists():
#             return []
#         return [f.name for f in tpl_dir.glob("*.j2")]


# class GetLanguagesTool(AsyncAgentTool):
#     def __init__(self):
#         super().__init__(
#             "get_supported_languages",
#             "List supported translation languages.",
#             "{}"
#         )

#     async def execute(self, params: Dict[str, Any]) -> List[str]:
#         return list(_INSTALLED_LANGUAGES.keys())


# class GetStatusTool(AsyncAgentTool):
#     def __init__(self):
#         super().__init__(
#             "get_system_status",
#             "Get system status.",
#             "{}"
#         )

#     async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
#         return {
#             "rag_service": rag_service.get_indexing_status(),
#             "translation_service": list(_INSTALLED_LANGUAGES.keys()),
#             "agent_service": True
#         }


# class CustomAsyncAgentExecutor:
#     def __init__(self, llm: ChatGoogleGenerativeAI, tools: List[AsyncAgentTool]):
#         self.llm = llm
#         self.tools = {t.name: t for t in tools}
#         self.max_iterations = 6
#         self.analyzed_docs = {}
#         self.analysis_expiry = timedelta(hours=1)  # Add missing analysis_expiry
#         self.planning_prompt = ChatPromptTemplate.from_template("""
# You are a planning agent that outputs a JSON array of tool calls only. Analyze the user request and create a logical sequence of tool calls if required. 

# Available tools:
# {tools}

# User request: {user_input}
# Context (document_id): {context}
# Language Context: Input={input_lang}, Output={output_lang}

# Tool Selection Rules:
# 1. No context → "general_chat"
# 2. If context has document_id AND this is the first document analysis request OR the user explicitly requests a full or detailed document analysis (e.g., "detailed analysis", "full review", "comprehensive summary") → "document_analysis"
# 3. If context has document_id AND the user asks for shorter summaries, overviews, or specific questions about the document → "rag_chat"
# 4. If context has document_id AND user has multiple questions → "batch_questions"
# 5. Translation → "translate_text"
# 6. Other tools: "generate_document", "get_document_info", "get_available_templates", "get_supported_languages", "get_system_status"

# **MULTI-STEP PROCESSING**: For queries like "summarize and translate", create multiple tool calls:
# - First: document analysis (if no previous analysis exists) OR rag_chat (for subsequent queries or short summaries on the same document) (for content)
# - Then: translate_text (for translation)

# **TRANSLATION VALIDATION**: When planning translation, ensure quality by:
# - Checking for garbage patterns in results
# - Auto-fallback to Gemini if Argos translation produces garbage
# - Return original text with note if both fail

# Examples:
# - No context: [{{"tool":"general_chat","params":{{"user_question":"What is IPC 420"}}}}]
# - Specific Q with doc: [{{"tool":"rag_chat","params":{{"document_id":"1234","question":"What does this document say about X?"}}}}]
# - Analysis with doc: [{{"tool":"document_analysis","params":{{"document_id":"1234"}}}}]
# - Summarize + translate: [{{"tool":"document_analysis","params":{{"document_id":"1234"}}}}, {{ "tool":"translate_text","params":{{"text":"RESULT_FROM_PREVIOUS","source_lang":"en","target_lang":"hi"}}}}]

# Respond now:
# """)
#         self.integration_prompt = ChatPromptTemplate.from_template("""
# You are 'Nyay Mitra', an expert legal AI assistant from India. You have access to the following tool results:
# User Request: {user_input}
# Target Output Language: {output_lang}
# Tool Results:
# {tool_results}
 
# CRITICAL RULES:
# 1. If a RAG tool provided sources and content, use that content to answer the user's question - DO NOT ignore the sources
# 2. If the RAG tool answer seems generic or unhelpful, focus on the sources provided to create your response
# 3. If a translation was performed, present the translated version as per the user's request
# 4. ONLY use information from the tool results - DO NOT add external information
# 5. If no useful tool results are available, respond with "I don't have enough information to answer that."
# 6. When sources are provided, create a coherent response based on that source content
# 7. TRANSLATION QUALITY CHECK: If translation result contains patterns like "A person who is a person", "To make a good way", excessive asterisks, or meaningless repetition, ignore the translation and use the original text instead

# Synthesize the tool results into a clear, well-formatted response. Preserve all legal information while improving readability.
# """)
        
#     # ----------------------- Document Analysis Tracking -----------------------
#     def should_analyze_document(self, doc_id: str, version: int = None) -> bool:
#         """Determine if the document needs analysis."""
#         info = self.analyzed_docs.get(doc_id)
#         if not info:
#             return True
#         if version is not None and info.get("version") != version:
#             return True
#         if datetime.utcnow() - info["timestamp"] > self.analysis_expiry:
#             return True
#         return False

#     def record_document_analysis(self, doc_id: str, version: int = None):
#         """Mark a document as analyzed."""
#         self.analyzed_docs[doc_id] = {"timestamp": datetime.utcnow(), "version": version}

#     def invalidate_document_analysis(self, doc_id: str):
#         """Invalidate a previously analyzed document."""
#         if doc_id in self.analyzed_docs:
#             del self.analyzed_docs[doc_id]
#             logger.info(f"Invalidated analysis cache for document {doc_id}")
#     # --------------------------------------------------------------------------

#     def _is_translation_garbage_at_integration(self, text: str) -> bool:
#         """Quick garbage detection at integration level."""
#         if not text:
#             return False
            
#         garbage_indicators = [
#             r'A person who is a person',
#             r'A person who has been a very important, but is a very important',
#             r'a small, a small, a small',
#             r'To make a (?:good way|word|price)',
#             r'\*{20,}',  # 20+ asterisks
#             r'_{20,}',   # 20+ underscores
#             r'Affected by the scent of abbey',
#             r'\[+\]\s*\[+\]',  # Repeated [+] patterns
#         ]
        
#         return any(re.search(pattern, text, re.IGNORECASE) for pattern in garbage_indicators)

#     async def _gemini_integration_fallback(self, text: str, src: str, tgt: str) -> str:
#         """Gemini fallback at integration level."""
#         try:
#             lang_names = {'en': 'English', 'hi': 'Hindi', 'es': 'Spanish', 'fr': 'French', 'bn': 'Bengali', 'ur': 'Urdu'}
#             src_name = lang_names.get(src, src.upper())
#             tgt_name = lang_names.get(tgt, tgt.upper())
            
#             prompt = f"Translate this text from {src_name} to {tgt_name}. Return only the translated text:\n\n{text}"
#             response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            
#             if response and response.content:
#                 return response.content.strip()
#             return None
#         except Exception as e:
#             logger.error(f"Integration-level Gemini fallback failed: {e}")
#             return None
    
#     def _extract_content_for_chaining(self, result_data: Dict) -> str:
#         """Extract the right content for chaining to next tool."""
#         result = result_data["result"]
#         tool_name = result_data["tool"]
        
#         if tool_name == "rag_chat":
#             if isinstance(result, dict):
#                 answer = result.get("answer", "")
#                 sources = result.get("sources", "")
                
#                 # CRITICAL FIX: Only use sources as fallback when answer is truly generic
#                 # If RAG returned a valid summary, always use the answer, never the sources
#                 generic_indicators = [
#                     "please provide me with the document",
#                     "i need the text",
#                     "you would like me to summarize", 
#                     "provide me with the document"
#                 ]
                
#                 # More precise check - only trigger fallback for exact generic phrases
#                 is_truly_generic = any(indicator in answer.lower() for indicator in generic_indicators)
                
#                 if is_truly_generic and sources and len(answer.split()) < 15:
#                     logger.info("RAG answer is truly generic (requesting document), using sources for chaining")
#                     # Clean up the source format for better translation
#                     source_content = re.sub(r'Source \d+:\s*', '', sources)
#                     source_content = re.sub(r'\n---\n', ' ', source_content)
#                     source_content = re.sub(r'\.{3,}', '', source_content)  # Remove truncation dots
#                     return source_content.strip()
                
#                 # DEFAULT: Always use the answer field for valid summaries
#                 logger.info(f"Using RAG answer for chaining: {answer[:100]}...")
#                 return answer
#             return str(result)
        
#         elif tool_name == "document_analysis":
#             # CRITICAL FIX: Use summary block instead of entire analysis for chaining
#             return self.extract_summary_block(str(result))
        
#         else:
#             if isinstance(result, dict) and "answer" in result:
#                 return result["answer"]
#             return str(result)

#     def _create_summary_from_sources(self, sources: str, user_request: str) -> str:
#         """Create a direct summary from source content when RAG answer fails."""
#         # Clean up sources format
#         cleaned_sources = re.sub(r'Source \d+:\s*', '', sources)
#         cleaned_sources = re.sub(r'\n---\n', '\n\n', cleaned_sources)
#         cleaned_sources = re.sub(r'\.{3,}', '', cleaned_sources)  # Remove truncation indicators
        
#         content = cleaned_sources.strip()
        
#         # Try to identify document type and create appropriate summary
#         if "statement of facts" in content.lower():
#             return f"**Document Summary:**\n\nThis appears to be a legal Statement of Facts document with the following key information:\n\n{content}"
#         elif "petitioner" in content.lower() and "respondent" in content.lower():
#             return f"**Legal Case Summary:**\n\nThis document outlines a legal case with the following details:\n\n{content}"
#         elif "contract" in content.lower():
#             return f"**Contract-Related Document Summary:**\n\nThis document contains contract-related information:\n\n{content}"
#         else:
#             return f"**Document Summary:**\n\n{content}"

#     def extract_summary_block(self, text: str) -> str:
#         """Extract summary block from document analysis result."""
#         # Add this helper function that was referenced but missing
#         if not text:
#             return text
            
#         # Try to extract just the summary section if it exists
#         summary_match = re.search(r'(?i)(summary|overview)[\s:]*\n*(.*?)(?=\n\n[A-Z][A-Za-z\s]*:|$)', text, re.DOTALL)
#         if summary_match:
#             return summary_match.group(2).strip()
        
#         # If no clear summary section, return first portion
#         return text[:2000] if len(text) > 2000 else text
        
#     async def execute(self, user_input: str, context: str = "", input_lang: str = "en", output_lang: str = "en") -> Dict[str, Any]:
#         tools_desc = "\n".join(f"- {n}: {t.description}" for n, t in self.tools.items())
#         formatted_messages = self.planning_prompt.format_messages(
#             tools=tools_desc,
#             user_input=user_input,
#             context=context or "EMPTY",
#             input_lang=input_lang,
#             output_lang=output_lang,
#             max_iter=self.max_iterations,
#         )
#         logger.info(f"Sending planning prompt: {formatted_messages}")

#         try:
#             plan = await asyncio.wait_for(self.llm.ainvoke(formatted_messages), timeout=30)
#         except asyncio.TimeoutError:
#             logger.error("Planning prompt timed out.")
#             return {"response": "Planning failed due to timeout.", "tools_used": [], "intermediate_steps": [], "raw_results": [], "translation_performed": False, "processing_language": input_lang}
#         except Exception as e:
#             logger.error(f"Planning prompt failed: {e}")
#             return {"response": "Planning failed due to an error.", "tools_used": [], "intermediate_steps": [], "raw_results": [], "translation_performed": False, "processing_language": input_lang}

#         raw_content = plan.content.strip()
#         logger.info(f"Received planning response: {raw_content[:200]}...")

#         # Extract JSON plan
#         json_text = raw_content
#         match = re.search(r"```json\s*(.*?)\s*```", raw_content, re.DOTALL | re.IGNORECASE)
#         if match:
#             json_text = match.group(1)
#             logger.info("Extracted JSON from markdown fences in planner output.")

#         try:
#             calls = json.loads(json_text)
#             if not isinstance(calls, list):
#                 raise ValueError("Planning output JSON is not a list")
#         except Exception as e:
#             logger.warning(f"Plan parse failed: {e}. Falling back to general_chat")
#             calls = [{"tool": "general_chat", "params": {"user_question": user_input}}]

#         # FORCE first call to document_analysis if context exists
#         if context and calls:
#             first_call = calls[0]
#             doc_version = first_call.get("params", {}).get("version")
#             if first_call.get("tool") in ["rag_chat", "batch_questions"] and self.should_analyze_document(context, version=doc_version):
#                 logger.info(f"Forcing first call to 'document_analysis' for new document {context}")
#                 first_call["tool"] = "document_analysis"
#                 first_call["params"] = {"document_id": context}
#                 self.record_document_analysis(context, version=doc_version)

#         results, used, intermediate = [], [], []
#         translation_performed = False

#         for call in calls[: self.max_iterations]:
#             name = call.get("tool")
#             params = call.get("params", {})
#             tool = self.tools.get(name)
#             if not tool:
#                 logger.error(f"Unknown tool: {name}")
#                 continue

#             # Chain previous content
#             if params.get("text") == "RESULT_FROM_PREVIOUS" and results:
#                 params["text"] = self._extract_content_for_chaining(results[-1])
#                 logger.info(f"Chaining content to {name}: {params['text'][:100]}...")

#             try:
#                 # Use timeout for async tool execution
#                 res = await asyncio.wait_for(tool.execute(params), timeout=90)
                
#                 # RESTORE: Auto-enqueue translation after document_analysis if output_lang != "en"
#                 if name == "document_analysis" and output_lang != "en":
#                     # Check if translation is not already planned to avoid duplicates
#                     if not any(c.get("tool") == "translate_text" for c in calls):
#                         summary_text = self.extract_summary_block(res)[:2000]  # limit length
#                         calls.append({
#                             "tool":"translate_text",
#                             "params": {
#                                 "text": summary_text,
#                                 "source_lang": "en",
#                                 "target_lang": output_lang
#                             }
#                         })
#                         logger.info(f"Auto-enqueued translation for document_analysis result")
#                     else:
#                         logger.info("Translation already planned, skipping auto-enqueue for document_analysis")
                
#                 # RESTORE: Auto-enqueue translation after rag_chat if needed
#                 if name == "rag_chat" and isinstance(res, dict) and output_lang != "en":
#                     # Check if translation is not already planned to avoid duplicates
#                     if not any(c.get("tool") == "translate_text" for c in calls):
#                         content_to_translate = self._extract_content_for_chaining({"tool": "rag_chat", "result": res})
#                         calls.append({
#                             "tool": "translate_text",
#                             "params": {
#                                 "text": content_to_translate,
#                                 "source_lang": "en",
#                                 "target_lang": output_lang
#                             }
#                         })
#                         logger.info(f"Auto-enqueued translation for rag_chat result")
#                     else:
#                         logger.info("Translation already planned, skipping auto-enqueue for rag_chat")

#                 if name == "translate_text":
#                     translation_performed = True

#             except asyncio.TimeoutError:
#                 logger.error(f"Tool {name} timed out for params: {params}")
#                 res = f"Error: Tool {name} timed out."
#             except Exception as e:
#                 logger.error(f"Tool {name} failed: {e}")
#                 res = f"Error executing {name}: {e}"

#             results.append({"tool": name, "result": res})
#             used.append(name)
#             intermediate.append({"tool": name, "params": params, "result": res})

#         # Enhanced integration with translation validation
#         final_resp = await self._integrate_results_with_enhanced_validation(user_input, results, output_lang)

#         # Auto-translate if needed
#         if not translation_performed and input_lang != output_lang and output_lang != "en":
#             try:
#                 if input_lang in _INSTALLED_LANGUAGES and output_lang in _INSTALLED_LANGUAGES:
#                     logger.info(f"Auto-translating final response from {input_lang} to {output_lang}")
#                     translated_resp = await asyncio.get_event_loop().run_in_executor(
#                         None, translate_text, final_resp, input_lang, output_lang
#                     )
#                     if not translated_resp.startswith("Error:"):
#                         final_resp = translated_resp
#                         translation_performed = True
#                         used.append("translate_text")
#             except Exception as e:
#                 logger.warning(f"Auto-translation failed: {e}")

#         # Add disclaimer if relevant
#         if any(t in ["document_analysis", "rag_chat", "batch_questions"] for t in used):
#             final_resp += (
#                 "\n\n*This information is for educational purposes only. "
#                 "Please consult a qualified legal professional.*"
#             )

#         # Log fallback usage - only for critical errors, not harmless ones
#         critical_errors = [r for r in results if isinstance(r.get("result", ""), str) and 
#                           any(err in r["result"] for err in ["timed out", "Planning failed", "Document ID is required"])]
#         if critical_errors:
#             logger.info(f"Critical errors triggered fallback for user_input={user_input[:50]}: {[r['result'][:100] for r in critical_errors]}")

#         return {
#             "response": final_resp,
#             "tools_used": used,
#             "intermediate_steps": intermediate,
#             "raw_results": results,
#             "translation_performed": translation_performed,
#             "processing_language": input_lang
#         }

#     async def _integrate_results_with_enhanced_validation(self, user_input: str, results: List[Dict], output_lang: str) -> str:
#         """Enhanced integration with translation validation and fallback logic."""
#         if not results:
#             return "No results were generated."
        
#         # Check for critical errors first
#         error_results = [r for r in results if isinstance(r["result"], str) and r["result"].startswith("Error:")]
#         if error_results:
#             return f"Errors occurred: {'; '.join([r['result'] for r in error_results])}"
        
#         # NEW: Check for garbage translations in results and attempt fallback
#         for i, result in enumerate(results):
#             if result["tool"] == "translate_text":
#                 translated_text = result["result"]
#                 if self._is_translation_garbage_at_integration(translated_text):
#                     logger.warning(f"Garbage translation detected at integration level")
                    
#                     # Attempt to find original text for retranslation
#                     original_text = self._extract_original_text_for_retranslation(results, i)
#                     if original_text:
#                         gemini_translation = await self._gemini_integration_fallback(original_text, "en", output_lang)
#                         if gemini_translation and not self._is_translation_garbage_at_integration(gemini_translation):
#                             result["result"] = gemini_translation
#                             logger.info("Successfully replaced garbage translation with Gemini fallback")
#                         else:
#                             result["result"] = f"{original_text}\n\n[Note: Translation failed, showing original text]"
#                             logger.info("Gemini fallback also failed, returning original text")
        
#         # Special handling for single RAG result - be more conservative
#         if len(results) == 1 and results[0]["tool"] == "rag_chat":
#             result = results[0]["result"]
#             if isinstance(result, dict):
#                 answer = result.get("answer", "")
#                 sources = result.get("sources", "")
                
#                 # CRITICAL: Only use sources fallback for truly generic responses
#                 # Be very specific about what constitutes "generic"
#                 truly_generic_phrases = [
#                     "please provide me with the document",
#                     "i need the text of the document", 
#                     "you would like me to summarize"
#                 ]
                
#                 is_truly_generic = any(phrase in answer.lower() for phrase in truly_generic_phrases)
#                 is_very_short = len(answer.split()) < 15  # Less than 15 words
                
#                 if is_truly_generic and is_very_short and sources:
#                     logger.info("Using sources instead of truly generic RAG answer for integration")
#                     return self._create_summary_from_sources(sources, user_input)
                
#                 # DEFAULT: Use the RAG answer as-is for any substantial response
#                 if answer:
#                     logger.info("Using RAG answer directly for integration")
#                     return answer
        
#         # Normal integration via LLM
#         tool_text = "\n---\n".join([
#             f"Tool: {r['tool']}\nResult: {r['result']}" 
#             for r in results
#         ])
        
#         try:
#             integration_messages = self.integration_prompt.format_messages(
#                 user_input=user_input,
#                 output_lang=output_lang,
#                 tool_results=tool_text
#             )
            
#             integration_response = await self.llm.ainvoke(integration_messages)
            
#             if integration_response and integration_response.content:
#                 integrated = integration_response.content.strip()
                
#                 # Validate the integration - if it's still generic despite good sources, use fallback
#                 if any(indicator in integrated.lower() for indicator in ["please provide", "i need", "you would like me to"]):
#                     logger.warning("Integration still produced generic response, using fallback")
#                     return self._fallback_integration(results)
                
#                 return integrated
#             else:
#                 return self._fallback_integration(results)
                
#         except Exception as e:
#             logger.error(f"Integration failed: {e}")
#             return self._fallback_integration(results)

#     def _extract_original_text_for_retranslation(self, results: List[Dict], translation_index: int) -> str:
#         """Extract the original text that was supposed to be translated."""
#         if translation_index > 0:
#             # Look at the previous result to find the original content
#             previous_result = results[translation_index - 1]
#             if previous_result["tool"] == "document_analysis":
#                 return self.extract_summary_block(str(previous_result["result"]))
#             elif previous_result["tool"] == "rag_chat":
#                 if isinstance(previous_result["result"], dict):
#                     return previous_result["result"].get("answer", "")
#             return str(previous_result["result"])
#         return None

#     async def _integrate_results_with_fallback(self, user_input: str, results: List[Dict], output_lang: str) -> str:
#         """Legacy method - redirects to enhanced validation."""
#         return await self._integrate_results_with_enhanced_validation(user_input, results, output_lang)

#     def _fallback_integration(self, results: List[Dict]) -> str:
#         """Enhanced fallback when integration fails."""
#         if len(results) == 1:
#             result = results[0]["result"]
#             tool_name = results[0]["tool"]
            
#             if tool_name == "rag_chat" and isinstance(result, dict):
#                 sources = result.get("sources", "")
#                 answer = result.get("answer", "")
                
#                 # Use sources if answer is problematic
#                 generic_indicators = ["please provide", "i need", "you would like me to"]
#                 if any(indicator in answer.lower() for indicator in generic_indicators) and sources:
#                     return self._create_summary_from_sources(sources, "summary request")
#                 elif answer:
#                     return answer
#                 else:
#                     return str(result)
            
#             return str(result)
        
#         # Multiple results - format them nicely
#         formatted_results = []
#         for r in results:
#             tool_display = r['tool'].replace('_', ' ').title()
#             if isinstance(r["result"], dict) and "answer" in r["result"]:
#                 formatted_results.append(f"**{tool_display}:**\n{r['result']['answer']}")
#             else:
#                 formatted_results.append(f"**{tool_display}:**\n{r['result']}")
        
#         return "\n\n".join(formatted_results)

#     def _fallback(self, results: List[Dict[str, Any]]) -> str:
#         """Simple fallback method (kept for compatibility)."""
#         return self._fallback_integration(results)


# class AgentService:
#     def __init__(self):
#         self.llm: Optional[ChatGoogleGenerativeAI] = None
#         self.executor: Optional[CustomAsyncAgentExecutor] = None
#         self.initialized = False

#     async def initialize(self):
#         if self.initialized:
#             return
#         self.llm = ChatGoogleGenerativeAI(
#             model="gemini-2.0-flash",
#             temperature=0.2,
#             max_tokens=4096,
#             google_api_key=settings.GEMINI_API_KEY
#         )
#         tools = [
#             GeneralChatTool(),
#             DocumentAnalysisTool(),
#             RagChatTool(),
#             BatchQuestionsTool(),
#             TranslateTool(llm=self.llm),  # PASS LLM INSTANCE
#             GenerateDocumentTool(),
#             DocumentInfoTool(),
#             GetTemplatesTool(),
#             GetLanguagesTool(),
#             GetStatusTool()
#         ]
#         self.executor = CustomAsyncAgentExecutor(self.llm, tools)
#         self.initialized = True

#     async def invoke(self, message: str, document_id: Optional[str] = None, 
#                     session_id: Optional[str] = None, input_language: Optional[str] = None, 
#                     output_language: Optional[str] = None, reset_caches: bool = False):
#         if not self.initialized:
#             await self.initialize()

#         # Add cache reset option for debugging
#         if reset_caches:
#             logger.info("Resetting caches due to reset_caches=True")
#             if hasattr(self.executor, 'analyzed_docs'):
#                 self.executor.analyzed_docs.clear()
#             self.reset_translation_service()

#         clean_context = ""
#         if document_id and isinstance(document_id, str) and document_id.strip():
#             clean_context = document_id.strip()
        
#         # Handle language parameters - default to English if not provided
#         input_lang = input_language or "en"
#         output_lang = output_language or "en"
        
#         # Translate input message to English for better processing if needed
#         processed_message = message
#         if input_lang != "en" and input_lang in _INSTALLED_LANGUAGES:
#             try:
#                 logger.info(f"Translating input from {input_lang} to English for processing")
#                 translated_message = await asyncio.get_event_loop().run_in_executor(
#                     None, translate_text, message, input_lang, "en"
#                 )
#                 if not translated_message.startswith("Error:"):
#                     processed_message = translated_message
#                     logger.info("Input successfully translated to English for processing")
#             except Exception as e:
#                 logger.warning(f"Input translation failed, using original: {e}")
            
#         result = await self.executor.execute(
#             processed_message, 
#             context=clean_context, 
#             input_lang=input_lang, 
#             output_lang=output_lang
#         )
#         result["session_id"] = session_id or result.get("session_id") or str(uuid.uuid4())
#         return result

#     def reset_translation_service(self):
#         """Reset translation service cache - useful for debugging translation issues."""
#         try:
#             # Reset TranslateTool failures if it exists
#             for tool in self.executor.tools.values() if self.executor else []:
#                 if hasattr(tool, '_translation_failures'):
#                     tool._translation_failures.clear()
#                     logger.info("Translation tool cache reset successfully")
#             return True
#         except Exception as e:
#             logger.error(f"Failed to reset translation service: {e}")
#             return False

#     def get_capabilities(self) -> Dict[str, Any]:
#         return {
#             "name": "Nyay Mitra",
#             "version": "2.0.0",
#             "model": "gemini-2.0-flash",
#             "tools": [
#                 {"name": t.name, "description": t.description, "params": t.parameter_schema}
#                 for t in self.executor.tools.values()
#             ] if self.executor else [],
#             "max_iterations": self.executor.max_iterations if self.executor else 6,
#             "supported_languages": list(_INSTALLED_LANGUAGES.keys()),
#             "disclaimer": "This is an AI assistant for educational purposes only. Consult a qualified legal professional."
#         }


# enhanced_agent_service = AgentService()