from prompts.loader import render


def build_intent_prompt(query: str, has_document: bool) -> str:
    """Classifier prompt; the reply must be JSON like {"intent": "legal_explanation"}."""
    return render(
        "intent/classifier",
        query=query,
        document_present="yes" if has_document else "no",
    )
