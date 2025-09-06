import httpx
import typing as t
import traceback

from utils.config import settings
from utils.logger import logger

client = httpx.AsyncClient(timeout=60.0) # Set a longer timeout for potentially slow models

async def classify_document_with_hf(file_content: bytes, filename: str) -> t.Dict[str, t.Any]:
    """
    Calls the external Hugging Face Space API to classify a legal document.
    """
    api_url = settings.HF_SPACE_API_URL
    api_key = settings.HF_SPACE_API_KEY

    if not api_url or "your-space-name" in api_url:
        logger.error("HF_SPACE_API_URL is not configured.")
        return {"error": "Legal classifier service is not configured."}

    headers = {
        "Authorization": f"Bearer {api_key}"
    }

    files = {
        "file": (filename, file_content, "application/octet-stream")
    }

    params = {
        "top_k": 3,
        "threshold": 0.5
    }

    try:
        logger.info(f"Sending document '{filename}' to HF classifier with params: {params}")
        
        response = await client.post(api_url, files=files, headers=headers, params=params)

        response.raise_for_status()

        logger.info(f"Received successful classification for '{filename}'")
        return response.json()

    except httpx.HTTPStatusError as e:
        error_detail = e.response.json().get("detail", e.response.text)
        logger.error(f"HTTP error from HF Space API: {e.response.status_code} - {error_detail}")
        return {"error": f"Classifier service returned an error: {error_detail}"}
    except httpx.RequestError as e:
        logger.error(f"Network error calling HF Space API: {e}")
        return {"error": f"Could not connect to the legal classifier service: {e}"}
    except Exception as e:
        logger.error(f"An unexpected error occurred when calling HF Space: {e}\n{traceback.format_exc()}")
        return {"error": "An unexpected error occurred."}

