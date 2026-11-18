from prompts.loader import render


def build_translation_prompt(text: str, source_name: str, target_name: str) -> str:
    """Language names, not codes, e.g. "Hindi". The reply should be the translation only."""
    return render("translation/translate", text=text, source_name=source_name, target_name=target_name)
