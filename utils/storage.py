import asyncio
import re
import uuid
from pathlib import PurePath
from typing import Optional

from fastapi import UploadFile
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

from services.document_ownership import (
    MANIFESTS_PREFIX,
    UPLOADS_PREFIX,
    DocumentOwner,
    build_manifest,
    manifest_path,
    is_valid_document_id,
    parse_manifest,
)
from utils.config import settings
from utils.logger import logger

api = HfApi()


def _repo_id() -> str:
    return f"{settings.HF_USERNAME}/{settings.HF_STORAGE_REPO}"


async def upload_to_hf_hub(file: UploadFile, owner: DocumentOwner, upload_id: Optional[str] = None) -> str | None:
    """
    Store the file and its ownership manifest in a single commit, so a file
    never exists in the repo without its owner. Returns the file URL.
    """
    try:
        repo_id = _repo_id()
        logger.info(f"Preparing to upload '{file.filename}' to HF Hub repo: {repo_id}")

        # The storage file name doubles as the document_id
        document_id = upload_id or str(uuid.uuid4())
        path_in_repo = storage_path(document_id, file.filename)

        contents = await file.read()

        operations = [
            CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=contents),
            CommitOperationAdd(
                path_in_repo=manifest_path(document_id),
                path_or_fileobj=build_manifest(document_id, owner, file.filename),
            ),
        ]

        # A deletion racing an upload must win. Retry a changed repository head
        # only after checking the deletion marker again.
        await asyncio.to_thread(
            _commit_upload, document_id,
            repo_id=repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=f"Upload {document_id}",
            token=settings.HF_WRITE_TOKEN,
        )

        # Construct the direct access URL for the uploaded file
        file_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{path_in_repo}"

        logger.info(f"Successfully uploaded file. URL: {file_url}")
        return file_url

    except Exception as e:
        logger.error(f"Failed to upload {file.filename} to HF Hub. Error: {e}")
        return None


def storage_path(document_id: str, filename: Optional[str]) -> str:
    """
    uploads/<document_id>.<ext>. The extension is kept only when it is short
    and alphanumeric, so a client file name such as "report." or "a.b/c" can
    never produce a path whose name is not a valid document_id.
    """
    suffix = PurePath(filename or "").suffix.lstrip(".")
    extension = suffix if re.fullmatch(r"[A-Za-z0-9]{1,10}", suffix) else "bin"
    return f"{UPLOADS_PREFIX}{document_id}.{extension}"


def _marker(document_id: str) -> str:
    if not is_valid_document_id(document_id):
        raise ValueError("Invalid document ID")
    return f"deleted/{document_id}.json"


def is_deleted(document_id: str, revision=None) -> bool:
    # get_paths_info distinguishes an absent marker from an inaccessible repository.
    return bool(api.get_paths_info(repo_id=_repo_id(), paths=[_marker(document_id)],
                                   revision=revision, repo_type="dataset", token=settings.HF_WRITE_TOKEN))


def _commit_upload(document_id, **kwargs):
    # Legacy callers also use this path. Only advance the snapshot we checked.
    for attempt in range(3):
        head = api.repo_info(repo_id=_repo_id(), repo_type="dataset", token=settings.HF_WRITE_TOKEN).sha
        if is_deleted(document_id, head):
            raise ValueError("Upload has been deleted")
        try:
            return api.create_commit(parent_commit=head, **kwargs)
        except Exception as exc:
            if attempt == 2 or getattr(getattr(exc, "response", None), "status_code", None) not in (409, 412):
                raise


def remove_stored_document(document_id: str, owner: DocumentOwner) -> None:
    repo = dict(repo_id=_repo_id(), repo_type="dataset", token=settings.HF_WRITE_TOKEN)
    head = api.repo_info(**repo).sha
    snapshot = dict(**repo, revision=head)
    marker = _marker(document_id)
    if api.file_exists(filename=marker, **snapshot):
        with open(hf_hub_download(filename=marker, **snapshot), "rb") as saved:
            if parse_manifest(saved.read())[0] != owner:
                raise PermissionError("Document ownership mismatch")
        return

    files = api.list_repo_files(**snapshot)
    manifest = manifest_path(document_id)
    uploads = [path for path in files if path.startswith(f"{UPLOADS_PREFIX}{document_id}.")
               and "/" not in path[len(UPLOADS_PREFIX):]]
    if manifest in files:
        with open(hf_hub_download(filename=manifest, **snapshot), "rb") as saved:
            if parse_manifest(saved.read())[0] != owner:
                raise PermissionError("Document ownership mismatch")
    elif uploads:
        raise PermissionError("Document requires ownership backfill")
    operations = [CommitOperationDelete(path_in_repo=path) for path in uploads]
    if manifest in files:
        operations.append(CommitOperationDelete(path_in_repo=manifest))
    operations.append(CommitOperationAdd(path_in_repo=marker, path_or_fileobj=build_manifest(document_id, owner, None)))
    api.create_commit(**repo, parent_commit=head, operations=operations, commit_message=f"Delete upload {document_id}")


async def read_manifest_owner(document_id: str) -> Optional[DocumentOwner]:
    """The owner recorded in a document's manifest, or None when it has none."""
    path = manifest_path(document_id)
    exists = await asyncio.to_thread(
        api.file_exists, repo_id=_repo_id(), filename=path, repo_type="dataset", token=settings.HF_WRITE_TOKEN
    )
    if not exists:
        return None

    local_path = await asyncio.to_thread(
        hf_hub_download, repo_id=_repo_id(), filename=path, repo_type="dataset", token=settings.HF_WRITE_TOKEN
    )
    with open(local_path, "rb") as f:
        owner, _ = parse_manifest(f.read())
    return owner


async def write_manifest(document_id: str, owner: DocumentOwner, file_name: Optional[str]) -> None:
    """Record (or correct) the owner of an already-uploaded document."""
    await asyncio.to_thread(
        api.create_commit,
        repo_id=_repo_id(),
        repo_type="dataset",
        operations=[
            CommitOperationAdd(
                path_in_repo=manifest_path(document_id),
                path_or_fileobj=build_manifest(document_id, owner, file_name),
            )
        ],
        commit_message=f"Set owner of {document_id}",
        token=settings.HF_WRITE_TOKEN,
    )


async def load_manifests(repo_files: list[str]) -> dict[str, tuple[DocumentOwner, Optional[str]]]:
    """
    Read every manifest in the repo. Returns document_id → (owner, original file name).
    Unreadable manifests are skipped and logged; those documents stay unowned.
    """
    paths = [f for f in repo_files if f.startswith(MANIFESTS_PREFIX) and f.endswith(".json")]

    async def _load(path: str):
        try:
            local_path = await asyncio.to_thread(
                hf_hub_download,
                repo_id=_repo_id(),
                filename=path,
                repo_type="dataset",
                token=settings.HF_WRITE_TOKEN,
            )
            with open(local_path, "rb") as f:
                owner, file_name = parse_manifest(f.read())
            return path[len(MANIFESTS_PREFIX):-len(".json")], (owner, file_name)
        except Exception as e:
            logger.error(f"Skipping unreadable manifest '{path}': {e}")
            return None

    results = await asyncio.gather(*[_load(p) for p in paths])

    return dict(r for r in results if r is not None)
