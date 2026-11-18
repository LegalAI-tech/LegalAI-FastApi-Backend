"""
Prompts for analysing a whole document. The analysis agent picks a tier by
size: small documents go straight to DIRECT_ANALYSIS_PROMPT; medium ones are
summarised in batches and then analysed; large ones are analysed per section
and the section analyses are then combined. All tiers share the same rules
and output format.
"""

from prompts.loader import chat_template, load

_SHARED = {
    "rules": load("document_analysis/rules"),
    "output_format": load("document_analysis/output_format"),
}

# Small documents: one call over the full content
DIRECT_ANALYSIS_PROMPT = chat_template(
    ("human", "document_analysis/direct"), static=_SHARED, variables=("content",)
)

# Medium documents, step 1: summarise each batch of chunks
BATCH_SUMMARY_PROMPT = chat_template(
    ("human", "document_analysis/batch_summary"), variables=("content",)
)

# Medium documents, step 2: analyse the combined batch summaries
SUMMARIES_ANALYSIS_PROMPT = chat_template(
    ("human", "document_analysis/summaries_analysis"), static=_SHARED, variables=("summaries",)
)

# Large documents, step 1: analyse each section (introduction, main content, conclusion)
SECTION_ANALYSIS_PROMPT = chat_template(
    ("human", "document_analysis/section_analysis"), variables=("section_type", "content")
)

# Large documents, step 2: combine the section analyses
SECTIONS_SYNTHESIS_PROMPT = chat_template(
    ("human", "document_analysis/sections_synthesis"), static=_SHARED, variables=("section_analyses",)
)
