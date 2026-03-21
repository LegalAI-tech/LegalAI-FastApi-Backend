import re
from langchain_google_genai import ChatGoogleGenerativeAI
from utils.config import settings


chat_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=settings.GEMINI_API_KEY,
    temperature=0.7
)


def _extract_json(text: str) -> str:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return text


async def llm_generate(prompt: str) -> str:

    response = await chat_llm.ainvoke(prompt)

    if not response or not response.content:
        raise ValueError("LLM returned empty or null response")

    content = response.content.strip()

    # remove markdown code blocks if present
    if content.startswith("```"):
        content = content.strip("`")
        content = content.replace("json", "", 1).strip()

    # extract JSON object
    content = _extract_json(content)

    return content.strip()