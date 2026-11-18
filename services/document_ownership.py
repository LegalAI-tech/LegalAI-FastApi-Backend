"""
Who owns each document in the vector store, and how that survives restarts.

Every chunk carries the owner's tenant_id (and matter_id when known), and every
query is scoped to the caller's tenant. Each upload also gets a small manifest
next to it in the storage repo, so the startup rebuild restores the same
document_id and owner after /tmp is wiped.

Kept free of heavy imports so it can be unit-tested on its own.
"""

import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import urlparse


UPLOADS_PREFIX = "uploads/"
MANIFESTS_PREFIX = "manifests/"
MANIFEST_VERSION = 1

_DOCUMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


@dataclass(frozen=True)
class DocumentOwner:
    tenant_id: str
    matter_id: Optional[str] = None


def is_valid_document_id(document_id: Optional[str]) -> bool:
    return bool(document_id) and bool(_DOCUMENT_ID_PATTERN.match(document_id))


def document_id_from_storage(path_or_url: str) -> str:
    """
    uploads/<uuid>.pdf, or its https://…/resolve/main/uploads/<uuid>.pdf URL → <uuid>.
    The storage file name is the document_id, so it is stable across restarts.
    """
    path = PurePosixPath(urlparse(path_or_url).path if "://" in path_or_url else path_or_url)
    document_id = path.stem

    # Only files directly inside uploads/ are documents
    if path.parent.name != UPLOADS_PREFIX.rstrip("/") or not is_valid_document_id(document_id):
        raise ValueError(f"Cannot derive a document_id from storage path: {path_or_url!r}")

    return document_id


def manifest_path(document_id: str) -> str:
    if not is_valid_document_id(document_id):
        raise ValueError(f"Invalid document_id: {document_id!r}")
    return f"{MANIFESTS_PREFIX}{document_id}.json"


def build_manifest(document_id: str, owner: DocumentOwner, file_name: Optional[str]) -> bytes:
    return json.dumps({
        "version": MANIFEST_VERSION,
        "document_id": document_id,
        "tenant_id": owner.tenant_id,
        "matter_id": owner.matter_id,
        "file_name": file_name,
    }).encode("utf-8")


def parse_manifest(raw: bytes | str) -> tuple[DocumentOwner, Optional[str]]:
    """Returns (owner, original file name). Raises ValueError if the manifest has no owner."""
    data = json.loads(raw)
    tenant_id = data.get("tenant_id")

    if not tenant_id:
        raise ValueError("Manifest has no tenant_id")

    return DocumentOwner(tenant_id=tenant_id, matter_id=data.get("matter_id") or None), data.get("file_name")


def owner_metadata(owner: DocumentOwner) -> dict:
    # Chroma rejects None metadata values, so matter_id is omitted when unknown
    meta = {"tenant_id": owner.tenant_id}
    if owner.matter_id:
        meta["matter_id"] = owner.matter_id
    return meta


def tenant_where(tenant_id: str, **conditions) -> dict:
    """Chroma `where` clause matching all conditions within one tenant."""
    clauses = [{key: value} for key, value in conditions.items()]
    clauses.append({"tenant_id": tenant_id})
    return {"$and": clauses}
