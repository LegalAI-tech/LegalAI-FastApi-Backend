from fastapi import UploadFile
from huggingface_hub import HfApi
import uuid

from utils.config import settings
from utils.logger import logger

api = HfApi()

async def upload_to_hf_hub(file: UploadFile) -> str | None:
    """
    Uploads a file to the configured Hugging Face Dataset repository.

    Args:
        file: The file to be uploaded, received from a FastAPI endpoint.

    Returns:
        The public URL of the uploaded file, or None if the upload fails.
    """
    try:
        # Construct the full repository ID from our settings
        repo_id = f"{settings.HF_USERNAME}/{settings.HF_STORAGE_REPO}"
        logger.info(f"Preparing to upload '{file.filename}' to HF Hub repo: {repo_id}")

        # Create a unique filename to prevent overwriting files in the repo
        file_extension = file.filename.split('.')[-1] if '.' in file.filename else 'bin'
        path_in_repo = f"uploads/{uuid.uuid4()}.{file_extension}"

        # Read the file content as bytes
        contents = await file.read()

        # Upload the file using its byte content
        api.upload_file(
            path_or_fileobj=contents,
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            token=settings.HF_WRITE_TOKEN,
        )

        # Construct the direct access URL for the uploaded file
        file_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{path_in_repo}"

        logger.info(f"Successfully uploaded file. URL: {file_url}")
        return file_url

    except Exception as e:
        logger.error(f"Failed to upload {file.filename} to HF Hub. Error: {e}")
        return None
