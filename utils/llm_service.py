from langchain_google_genai import ChatGoogleGenerativeAI
from utils.config import settings


chat_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=settings.GEMINI_API_KEY,
    temperature=0.2   # keep lower for structured output stability
)


async def llm_generate(prompt: str) -> str:

    response = await chat_llm.ainvoke(prompt)

    # .text joins the text blocks; Gemini can return content as a list of blocks
    content = response.text.strip() if response else ""
    if not content:
        raise ValueError("LLM returned empty or null response")

    # Remove markdown fences only
    if "```" in content:
        parts = content.split("```")

        # choose block most likely containing JSON
        content = next(
            (p for p in parts if "{" in p),
            content
        )

        content = content.replace("json", "", 1).strip()

    return content