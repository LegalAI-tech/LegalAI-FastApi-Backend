from langgraph.graph import StateGraph, END

from orchestrator.state import GraphState

# Nodes
from orchestrator.nodes.workspace_context_node import workspace_context_node

from orchestrator.nodes.language_detection_node import language_detection_node
from orchestrator.nodes.translation_node import translation_node

from orchestrator.nodes.intent_router_node import intent_router_node

from orchestrator.nodes.document_ingestion_node import document_ingestion_node

from orchestrator.nodes.chat_node import chat_node
from orchestrator.nodes.rag_node import rag_node
from orchestrator.nodes.document_analysis_node import document_analysis_node

from orchestrator.nodes.synthesizer_node import synthesizer_node



# Routing Functions
def route_after_language_detection(state: GraphState):

    if state.get("use_translation"):
        return "translation_node"

    if state.get("storage_url"):
        return "document_ingestion_node"

    return "intent_router_node"

def route_after_translation(state: GraphState):

    if state.get("storage_url"):
        return "document_ingestion_node"

    return "intent_router_node"

def route_after_intent(state: GraphState):
    """
    Route execution to the required agents.
    Supports parallel execution.
    """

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
    """
    Decide if response translation is required.
    """

    if state.get("output_language") and state.get("output_language") != "en":
        return "translation_node"

    return END




# Build Graph
def build_graph():

    builder = StateGraph(GraphState)

    builder.add_node("workspace_context_node", workspace_context_node)

    builder.add_node("language_detection_node", language_detection_node)

    builder.add_node("translation_node", translation_node)

    builder.add_node("intent_router_node", intent_router_node)

    builder.add_node("document_ingestion_node", document_ingestion_node)

    builder.add_node("chat_node", chat_node)
    builder.add_node("rag_node", rag_node)
    builder.add_node("document_analysis_node", document_analysis_node)

    builder.add_node("synthesizer_node", synthesizer_node)


    builder.set_entry_point("workspace_context_node")

    
    # Initial nodes
    builder.add_edge(
        "workspace_context_node",
        "language_detection_node"
    )


    builder.add_edge(
        "workspace_context_node",
        "language_detection_node"
    )

    builder.add_conditional_edges(
        "language_detection_node",
        route_after_language_detection,
        {
            "translation_node": "translation_node",
            "document_ingestion_node": "document_ingestion_node",
            "intent_router_node": "intent_router_node"
        }
    )

    builder.add_conditional_edges(
        "translation_node",
        route_after_translation,
        {
            "document_ingestion_node": "document_ingestion_node",
            "intent_router_node": "intent_router_node"
        }
    )

    builder.add_edge(
        "document_ingestion_node",
        "intent_router_node"
    )


    # Intent Router → Parallel Agents
    builder.add_conditional_edges(
        "intent_router_node",
        route_after_intent,
        {
            "chat_node": "chat_node",
            "rag_node": "rag_node",
            "document_analysis_node": "document_analysis_node"
        }
    )


    # Agents → Synthesizer
    builder.add_edge("chat_node", "synthesizer_node")
    builder.add_edge("rag_node", "synthesizer_node")
    builder.add_edge("document_analysis_node", "synthesizer_node")


    # Synthesizer → Response Translation
    builder.add_conditional_edges(
        "synthesizer_node",
        route_after_synthesis,
        {
            "translation_node": "translation_node",
            END: END
        }
    )

    return builder.compile()


agent_graph = build_graph()