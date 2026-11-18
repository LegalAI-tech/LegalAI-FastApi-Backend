"""
Prompts for questions about one uploaded document.

The agent picks overview or question instructions; the RAG service wraps
them with the document text in a direct prompt (few chunks), or in a map
prompt per batch followed by a reduce prompt (many chunks).
"""

from langchain_core.prompts import ChatPromptTemplate

from prompts.loader import chat_template, load

DOCUMENT_OVERVIEW_INSTRUCTIONS = load("document_qa/overview")
DOCUMENT_QUESTION_INSTRUCTIONS = load("document_qa/question")

# A map step answers with exactly this when its batch has nothing relevant;
# the RAG service drops those answers before reducing.
NOT_FOUND_MARKER = "Not found in this section"


def build_direct_qa_prompt(instructions: str) -> ChatPromptTemplate:
    """Call-time inputs: context, question."""
    return chat_template(
        ("system", "document_qa/document"),
        ("human", "document_qa/direct_user"),
        static={"instructions": instructions},
        variables=("context", "question"),
    )


def build_map_prompt(instructions: str) -> ChatPromptTemplate:
    """Call-time inputs: context (one batch of chunks), question."""
    return chat_template(
        ("system", "document_qa/document"),
        ("human", "document_qa/map_user"),
        static={"instructions": instructions, "not_found_marker": NOT_FOUND_MARKER},
        variables=("context", "question"),
    )


# Call-time inputs: question, answers
REDUCE_PROMPT = chat_template(
    ("system", "document_qa/reduce_system"),
    ("human", "document_qa/reduce_user"),
    variables=("question", "answers"),
)
