from langchain_google_genai import ChatGoogleGenerativeAI
from utils.config import settings

chat_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=settings.GEMINI_API_KEY,
    temperature=0.7
)

async def llm_generate(prompt: str) -> str:
    response = await chat_llm.ainvoke(prompt)
    if not response or not response.content:
        raise ValueError("LLM returned empty or null response")
    
    content = response.content.strip()
    
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()
    
    return content