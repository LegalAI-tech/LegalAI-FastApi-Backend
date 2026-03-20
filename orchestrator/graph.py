from langgraph.graph import StateGraph, END

from orchestrator.state import GraphState

# Nodes
from orchestrator.nodes.workspace_context_node import workspace_context_node
from orchestrator.nodes.language_detection_node import language_detection_node
from orchestrator.nodes.translation_query_node import translation_query_node
from orchestrator.nodes.translation_response_node import translation_response_node
from orchestrator.nodes.intent_router_node import intent_router_node
from orchestrator.nodes.document_ingestion_node import document_ingestion_node
from orchestrator.nodes.chat_node import chat_node
from orchestrator.nodes.rag_node import rag_node
from orchestrator.nodes.document_analysis_node import document_analysis_node
from orchestrator.nodes.aggregator_node import aggregator_node   # ✅ NEW
from orchestrator.nodes.synthesizer_node import synthesizer_node



# Routing Functions

def route_after_language_detection(state: GraphState):

    storage_url = state.get("storage_url")

    if state.get("use_translation"):
        return "translation_query_node"

    if storage_url and storage_url not in ["", "string"]:
        return "document_ingestion_node"

    return "intent_router_node"


def route_after_translation_query(state: GraphState):

    storage_url = state.get("storage_url")

    if storage_url and storage_url not in ["", "string"]:
        return "document_ingestion_node"

    return "intent_router_node"


def route_after_intent(state: GraphState):

    routes = []

    if state.get("use_chat"):
        routes.append("chat_node")

    if state.get("use_rag"):
        routes.append("rag_node")

    if state.get("use_document_analysis"):
        routes.append("document_analysis_node")

    if not routes:
        routes.append("chat_node")

    return routes


def route_after_synthesis(state: GraphState):

    output_lang = state.get("output_language")

    if output_lang and output_lang not in ["en", "", "string"]:
        return "translation_response_node"

    return END



# Build Graph

def build_graph():

    builder = StateGraph(GraphState)

    # Nodes
    builder.add_node("workspace_context_node", workspace_context_node)
    builder.add_node("language_detection_node", language_detection_node)
    builder.add_node("translation_query_node", translation_query_node)
    builder.add_node("translation_response_node", translation_response_node)
    builder.add_node("intent_router_node", intent_router_node)
    builder.add_node("document_ingestion_node", document_ingestion_node)

    builder.add_node("chat_node", chat_node)
    builder.add_node("rag_node", rag_node)
    builder.add_node("document_analysis_node", document_analysis_node)

    builder.add_node("aggregator_node", aggregator_node)  
    builder.add_node("synthesizer_node", synthesizer_node)

    # Entry
    builder.set_entry_point("workspace_context_node")

    # Initial Flow
    builder.add_edge("workspace_context_node", "language_detection_node")

    # Language Detection Routing
    builder.add_conditional_edges(
        "language_detection_node",
        route_after_language_detection,
        {
            "translation_query_node": "translation_query_node",
            "document_ingestion_node": "document_ingestion_node",
            "intent_router_node": "intent_router_node"
        }
    )

    # Translation Routing
    builder.add_conditional_edges(
        "translation_query_node",
        route_after_translation_query,
        {
            "document_ingestion_node": "document_ingestion_node",
            "intent_router_node": "intent_router_node"
        }
    )

    # Ingestion → Intent
    builder.add_edge("document_ingestion_node", "intent_router_node")

    # Intent → Parallel Agents
    builder.add_conditional_edges(
        "intent_router_node",
        route_after_intent,
        {
            "chat_node": "chat_node",
            "rag_node": "rag_node",
            "document_analysis_node": "document_analysis_node"
        }
    )

    # Agents → Aggregator 
    builder.add_edge("chat_node", "aggregator_node")
    builder.add_edge("rag_node", "aggregator_node")
    builder.add_edge("document_analysis_node", "aggregator_node")

    # Aggregator → Synthesizer
    builder.add_edge("aggregator_node", "synthesizer_node")

    # Synthesizer → Translation / END
    builder.add_conditional_edges(
        "synthesizer_node",
        route_after_synthesis,
        {
            "translation_response_node": "translation_response_node",
            END: END
        }
    )

    # Final
    builder.add_edge("translation_response_node", END)

    return builder.compile()


agent_graph = build_graph()