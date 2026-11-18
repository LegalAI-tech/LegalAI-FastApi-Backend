from prompts.loader import chat_template


# Fills a template's "summary" field when the user asks for it to be
# auto-generated. Call-time input: facts
FACTS_SUMMARY_PROMPT = chat_template(
    ("system", "docgen/facts_summary_system"),
    ("human", "docgen/facts_summary_user"),
    variables=("facts",),
)
