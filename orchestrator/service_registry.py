from agents.general_chat_agent import GeneralChatAgent
from agents.rag_agent import RagAgent
from agents.document_analysis_agent import DocumentAnalysisAgent
from agents.translation_agent import TranslationAgent
from agents.language_detection_agent import LanguageDetectionAgent


class ServiceRegistry:
    """
    Central dependency container for orchestrator.

    Initializes all agents once and provides them
    to LangGraph nodes safely.
    """

    def __init__(self):

        self.general_chat_agent = GeneralChatAgent()

        self.rag_agent = RagAgent()

        self.document_analysis_agent = DocumentAnalysisAgent()

        self.translation_agent = TranslationAgent()

        self.language_detection_agent = LanguageDetectionAgent()


service_registry = ServiceRegistry()