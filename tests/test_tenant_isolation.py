import asyncio
from unittest.mock import patch

import pytest

from tests._stubs import FakeCollection  # must come before importing rag_service

import services.rag_service as rag_module
from services.document_ownership import (
    DocumentOwner,
    build_manifest,
    document_id_from_storage,
    owner_metadata,
    parse_manifest,
    tenant_where,
)
from services.rag_service import DocumentOwnershipConflict, rag_service
from utils.storage import storage_path


STORAGE_URL = "https://huggingface.co/datasets/acme/legal-doc-storage/resolve/main/uploads/doc-a.pdf"
LAWYER_A = "lawyer:A"
LAWYER_B = "lawyer:B"


@pytest.fixture(autouse=True)
def _isolated_hub():
    with patch.object(rag_module, "is_deleted", return_value=False):
        yield


def _chunks(document_id, count=3, **owner_meta):
    return {
        f"{document_id}--0--{i}": {"document_id": document_id, "chunk_index": i, **owner_meta}
        for i in range(count)
    }


def _fresh_service(rows=None):
    collection = FakeCollection()
    collection.rows.update(rows or {})
    rag_service.chroma_collection = collection
    rag_service.initialized = True
    rag_service.reindexing_in_progress = False
    rag_service._analysis_cache.clear()
    return collection


class _ManifestRecorder:
    def __init__(self):
        self.calls = []

    async def __call__(self, document_id, owner, file_name):
        self.calls.append((document_id, owner, file_name))


def _record_manifests(existing_owner=None):
    """Replace manifest storage: report `existing_owner` as already recorded, record writes."""
    async def read_manifest_owner(_document_id):
        return existing_owner

    recorder = _ManifestRecorder()
    rag_module.read_manifest_owner = read_manifest_owner
    rag_module.write_manifest = recorder
    return recorder


# ── Ownership rules ──────────────────────────────────────────────────────────

def test_storage_paths_always_give_a_valid_document_id():
    for name in ("Lease.pdf", "report.", "a.b/c", "notes", "x.toolongextension", "../../etc/passwd", None):
        path = storage_path("doc-a", name)
        assert path.startswith("uploads/doc-a.")
        assert document_id_from_storage(f"https://hf.co/resolve/main/{path}") == "doc-a", name
    assert storage_path("doc-a", "Lease.pdf") == "uploads/doc-a.pdf"


def test_document_id_comes_from_storage_file_name():
    assert document_id_from_storage(STORAGE_URL) == "doc-a"
    assert document_id_from_storage("uploads/doc-a.pdf") == "doc-a"


def test_unsafe_storage_names_are_rejected():
    for bad in ("uploads/../secrets.json", "uploads/a b.pdf", ""):
        try:
            document_id_from_storage(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_manifest_round_trip():
    owner = DocumentOwner(tenant_id=LAWYER_A, matter_id="m1")
    parsed_owner, file_name = parse_manifest(build_manifest("doc-a", owner, "Lease.pdf"))
    assert parsed_owner == owner
    assert file_name == "Lease.pdf"


def test_manifest_without_owner_is_rejected():
    try:
        parse_manifest(b'{"document_id": "doc-a"}')
    except ValueError:
        return
    raise AssertionError("accepted a manifest without tenant_id")


def test_owner_metadata_omits_unknown_matter():
    assert owner_metadata(DocumentOwner(tenant_id=LAWYER_A)) == {"tenant_id": LAWYER_A}


def test_tenant_where_always_scopes_by_tenant():
    assert tenant_where(LAWYER_A, document_id="doc-a") == {
        "$and": [{"document_id": "doc-a"}, {"tenant_id": LAWYER_A}]
    }


# ── Access checks in rag_service ─────────────────────────────────────────────

def test_owner_can_see_their_document():
    _fresh_service(_chunks("doc-a", tenant_id=LAWYER_A))
    assert rag_service.get_document_chunk_count("doc-a", LAWYER_A) == 3


def test_other_tenant_cannot_see_document():
    _fresh_service(_chunks("doc-a", tenant_id=LAWYER_A))
    assert rag_service.get_document_chunk_count("doc-a", LAWYER_B) == 0


def test_missing_tenant_is_denied():
    _fresh_service(_chunks("doc-a", tenant_id=LAWYER_A))
    assert rag_service.get_document_chunk_count("doc-a", None) == 0


def test_unowned_legacy_chunks_are_hidden_from_everyone():
    _fresh_service(_chunks("doc-a"))
    assert rag_service.get_document_chunk_count("doc-a", LAWYER_A) == 0


def test_answer_query_refuses_other_tenant():
    _fresh_service(_chunks("doc-a", tenant_id=LAWYER_A))
    result = asyncio.run(rag_service.answer_query(
        prompt="What is the rent?",
        document_id="doc-a",
        tenant_id=LAWYER_B,
        retrieval_mode="semantic",
        similarity_top_k=4,
        llm_prompt="{context}",
    ))
    assert result["status"] == "no_content"


def test_cached_analysis_is_not_served_to_other_tenant():
    _fresh_service(_chunks("doc-a", tenant_id=LAWYER_A))
    rag_service._analysis_cache[f"{LAWYER_A}:doc-a:direct:3"] = "Confidential summary"

    owner_view = asyncio.run(rag_service.get_suggestions_for_document(
        document_id="doc-a", tenant_id=LAWYER_A, analysis_mode="direct", similarity_top_k=3
    ))
    other_view = asyncio.run(rag_service.get_suggestions_for_document(
        document_id="doc-a", tenant_id=LAWYER_B, analysis_mode="direct", similarity_top_k=3
    ))

    assert owner_view == "Confidential summary"
    assert "Confidential" not in other_view


# ── Backfill ─────────────────────────────────────────────────────────────────

def test_assign_owner_claims_legacy_chunks_and_moves_them_to_storage_id():
    collection = _fresh_service(_chunks("random-legacy-id"))
    recorder = _record_manifests()

    outcome = asyncio.run(rag_service.assign_owner(
        storage_url=STORAGE_URL,
        owner=DocumentOwner(tenant_id=LAWYER_A, matter_id="m1"),
        legacy_document_id="random-legacy-id",
        file_name="Lease.pdf",
    ))

    assert outcome == {"document_id": "doc-a", "chunks_updated": 3}
    assert recorder.calls == [("doc-a", DocumentOwner(LAWYER_A, "m1"), "Lease.pdf")]
    assert rag_service.get_document_chunk_count("doc-a", LAWYER_A) == 3
    assert all(m["matter_id"] == "m1" for m in collection.rows.values())


def test_assign_owner_refuses_to_take_another_tenants_document():
    _fresh_service(_chunks("doc-a", tenant_id=LAWYER_A))
    recorder = _record_manifests()

    try:
        asyncio.run(rag_service.assign_owner(
            storage_url=STORAGE_URL, owner=DocumentOwner(tenant_id=LAWYER_B)
        ))
    except DocumentOwnershipConflict:
        assert recorder.calls == []
        assert rag_service.get_document_chunk_count("doc-a", LAWYER_A) == 3
        return

    raise AssertionError("reassigned another tenant's document")


def test_assign_owner_respects_the_manifest_when_nothing_is_indexed():
    _fresh_service()
    recorder = _record_manifests(existing_owner=DocumentOwner(tenant_id=LAWYER_A))

    try:
        asyncio.run(rag_service.assign_owner(
            storage_url=STORAGE_URL, owner=DocumentOwner(tenant_id=LAWYER_B)
        ))
    except DocumentOwnershipConflict:
        assert recorder.calls == []
        return

    raise AssertionError("rewrote another tenant's manifest")


def test_assign_owner_leaves_a_live_document_in_place():
    # This upload was deduplicated onto doc-live, which another matter document still uses
    collection = _fresh_service(_chunks("doc-live", tenant_id=LAWYER_A, matter_id="m1"))
    _record_manifests(existing_owner=DocumentOwner(tenant_id=LAWYER_A))

    outcome = asyncio.run(rag_service.assign_owner(
        storage_url=STORAGE_URL,
        owner=DocumentOwner(tenant_id=LAWYER_A, matter_id="m2"),
        legacy_document_id="doc-live",
    ))

    assert outcome == {"document_id": "doc-live", "chunks_updated": 0}
    assert all(m["document_id"] == "doc-live" and m["matter_id"] == "m1" for m in collection.rows.values())


if __name__ == "__main__":
    # Lets the suite run without pytest installed: python -m tests.test_tenant_isolation
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")
