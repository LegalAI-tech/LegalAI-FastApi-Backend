from typing import TypedDict, Optional, List, Dict, Any


class GraphState(TypedDict, total=False):

    # Request Inputs
    query: str
    session_id: Optional[str]
    document_id: Optional[str]
    conversation_id: Optional[str]

    input_language: Optional[str]
    output_language: Optional[str]

    history: Optional[List[dict]]
    previous_summary: Optional[str]

    storage_url: Optional[str]

    detected_language: Optional[str]
    translated_query: Optional[str]

    
    # Intent Flags
    use_chat: bool
    use_rag: bool
    use_document_analysis: bool
    use_translation: bool
    use_web: bool

    
    # Agent Outputs
    chat_response: Optional[str]

    rag_answer: Optional[str]
    rag_sources: Optional[str]

    document_analysis: Optional[str]

    translated_response: Optional[str]

    web_results: Optional[str]

    
    updated_summary: Optional[str]


    # Final Response
    final_response: Optional[str]

    agents_used: Optional[List[str]]
    execution_trace: Optional[List[Dict[str, Any]]]
    agent_outputs: Optional[Dict[str, Any]]

    
    # Status Tracking
    errors: List[str]