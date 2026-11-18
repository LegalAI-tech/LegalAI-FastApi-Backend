"""
Every LLM prompt in this service. The wording lives in Markdown files in the
sub-folders (see README.md); the modules here load and fill them in.

    chat.py               Main legal chat and its rolling conversation summary
    intent.py             Intent classifier used by the router
    synthesis.py          Final answer that merges all agent outputs
    document_qa.py        Questions about an uploaded document (direct and map-reduce)
    document_analysis.py  Whole-document analysis for small, medium and large files
    docgen.py             Statement of facts for generated legal documents
    translation.py        Translation between supported languages
    shared.py             Ground rules, legal guidance, audience and date for answer prompts
    loader.py             Reads the Markdown files and checks their placeholders

Conventions:
- Fixed prompts are UPPER_CASE constants; prompts built from runtime values are build_* functions.
- Placeholders in the Markdown files are written {{name}} and are checked strictly.
"""
