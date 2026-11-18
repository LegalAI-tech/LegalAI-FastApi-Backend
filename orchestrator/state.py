from typing import TypedDict, Optional, List, Dict, Any, Set
from typing_extensions import Annotated
from operator import add


def merge_dicts(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {**(a or {}), **(b or {})}


def merge_sets(a: Optional[Set[str]], b: Optional[Set[str]]) -> Set[str]:
    return (a or set()) | (b or set())


class GraphState(TypedDict, total=False):

    # Request Inputs
    query: str
    session_id: Optional[str]
    document_id: Optional[str]

    storage_url: Optional[str]
    filename: Optional[str]

    input_language: Optional[str]
    output_language: Optional[str]

    # Memory Context
    conversation_id: Optional[str]
    conversation_type: Optional[str]

    user_role: Optional[str]

    # Owner scope from the verified service token — never from the request body
    tenant_id: Optional[str]
    owner_matter_id: Optional[str]

    history: Optional[List[dict]]
    previous_summary: Optional[str]

    # Workspace fields
    matter_id: Optional[str]
    workspace_memory: Optional[Dict[str, Any]]
    normalized_workspace_memory: Optional[Dict[str, Any]]
    workspace_updates: Optional[Dict[str, Any]]

    # Language Processing
    detected_language: Optional[str]
    translated_query: Optional[str]
    translated_response: Optional[str]

    # Intent Routing
    use_chat: Optional[bool]
    use_rag: Optional[bool]
    use_document_analysis: Optional[bool]
    use_web: Optional[bool]
    use_translation: Optional[bool]

    # Agent Outputs
    chat_response: Optional[str]
    updated_summary: Optional[str]

    rag_answer: Optional[str]
    rag_sources: Optional[List[str]]

    document_analysis: Optional[str]

    web_results: Optional[str]

    # RAG Ingestion
    ingested_document_id: Optional[str]

    # Final Response
    final_response: Optional[str]

    # Execution Control
    executed_nodes: Annotated[Set[str], merge_sets]

    # Observability
    agents_used: Annotated[List[str], add]
    execution_trace: Annotated[List[Dict[str, Any]], add]
    agent_outputs: Annotated[Dict[str, Any], merge_dicts]

    errors: Annotated[List[str], add]