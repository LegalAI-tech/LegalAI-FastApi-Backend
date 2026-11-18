from prompts.loader import chat_template
from prompts.shared import CRIMINAL_CODE_GUIDANCE, GUARDRAILS


# Main legal chat. Call-time inputs: audience, today, summary, recent_block, user_input
MAIN_CHAT_PROMPT = chat_template(
    ("system", "chat/system"),
    ("human", "chat/user"),
    static={"guardrails": GUARDRAILS, "legal_guidance": CRIMINAL_CODE_GUIDANCE},
    variables=("audience", "today", "summary", "recent_block", "user_input"),
)


# Rolling summary — updates the existing summary with only the new message
# instead of regenerating from full history each turn, so input tokens stay
# bounded regardless of conversation length.
ROLLING_SUMMARY_PROMPT = chat_template(
    ("system", "chat/rolling_summary_system"),
    ("human", "chat/rolling_summary_user"),
    variables=("previous_summary", "new_message"),
)
