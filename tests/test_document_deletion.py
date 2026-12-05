import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import tests._stubs  # noqa: F401
from services.document_ownership import DocumentOwner, build_manifest
from services.rag_service import rag_service
from utils import storage

OWNER = DocumentOwner("lawyer:a", "matter-a")


def test_storage_commit_removes_content_and_manifest_and_retries_safely(tmp_path, monkeypatch):
    document_id = "d1"
    manifest = "manifests/d1.json"
    upload = "uploads/d1.pdf"
    files = {manifest: build_manifest(document_id, OWNER, "lease.pdf"), upload: b"private"}
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(sha="head")
    api.get_paths_info.side_effect = lambda paths, **kw: [p for p in paths if p in files]
    api.file_exists.side_effect = lambda filename, **kw: filename in files
    api.list_repo_files.side_effect = lambda **kw: list(files)

    def download(filename, **kw):
        path = tmp_path / "record"
        path.write_bytes(files[filename])
        return path

    monkeypatch.setattr(storage, "api", api)
    monkeypatch.setattr(storage, "hf_hub_download", download)
    monkeypatch.setattr(storage, "CommitOperationAdd", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(storage, "CommitOperationDelete", lambda **kw: SimpleNamespace(**kw))

    def commit(operations, parent_commit, **kw):
        assert parent_commit == "head"
        for op in operations:
            if hasattr(op, "path_or_fileobj"):
                files[op.path_in_repo] = op.path_or_fileobj
            else:
                del files[op.path_in_repo]
    api.create_commit.side_effect = commit
    with pytest.raises(PermissionError):
        storage.remove_stored_document(document_id, DocumentOwner("lawyer:b", "matter-b"))
    assert len(files) == 2
    storage.remove_stored_document(document_id, OWNER)
    storage.remove_stored_document(document_id, OWNER)
    assert set(files) == {"deleted/d1.json"}
    assert b"lease.pdf" not in files["deleted/d1.json"]
    assert api.create_commit.call_count == 1
    with pytest.raises(ValueError):
        storage._commit_upload(document_id)
    assert api.create_commit.call_count == 1


def test_delete_retries_vector_cleanup_and_denies_cached_reads(monkeypatch):
    collection = Mock()
    collection.get.return_value = {"metadatas": [{"tenant_id": OWNER.tenant_id, "matter_id": OWNER.matter_id}]}
    collection.delete.side_effect = [RuntimeError("database unavailable"), None]
    monkeypatch.setattr(rag_service, "chroma_collection", collection)
    monkeypatch.setattr(rag_service, "_analysis_cache", {"lawyer:a:d1:summary:2": "private"})
    with patch("services.rag_service.remove_stored_document") as remove:
        with pytest.raises(RuntimeError):
            asyncio.run(rag_service.delete_document("d1", OWNER))
        with patch("services.rag_service.is_deleted", return_value=True):
            assert rag_service.get_document_chunk_count("d1", OWNER.tenant_id) == 0
        asyncio.run(rag_service.delete_document("d1", OWNER))
        assert remove.call_count == 2
    assert not rag_service._analysis_cache
    collection.delete.assert_called_with(where={"document_id": "d1"})


def test_mismatched_vectors_prevent_storage_mutation(monkeypatch):
    collection = Mock()
    collection.get.return_value = {"metadatas": [{"tenant_id": "lawyer:b", "matter_id": "matter-b"}]}
    monkeypatch.setattr(rag_service, "chroma_collection", collection)
    with patch("services.rag_service.remove_stored_document") as remove:
        with pytest.raises(PermissionError):
            asyncio.run(rag_service.delete_document("d1", OWNER))
        remove.assert_not_called()
    collection.delete.assert_not_called()


def test_storage_lookup_failure_denies_indexed_content(monkeypatch):
    monkeypatch.setattr(rag_service, "chroma_collection", Mock())
    with patch("services.rag_service.is_deleted", side_effect=OSError("unreachable")):
        assert rag_service.get_document_chunk_count("d1", OWNER.tenant_id) == 0
    rag_service.chroma_collection.get.assert_not_called()
