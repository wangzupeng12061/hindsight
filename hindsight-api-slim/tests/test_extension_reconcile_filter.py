"""Tests for the bulk extension-reconcile pre-filters.

These back the phase-2 optimisation in ``run_migrations_for_schemas``: instead of
opening a fresh connection and probing ~9 catalog rows per tenant schema (the loop
that timed out Helm pre-upgrade hooks at ~20k tenants), one bulk query per backend
identifies the schemas that are NOT already at the configured index/column shape.

Two layers:
- Fast, deterministic unit tests for the pure decision functions
  (``_vector_schema_is_current`` / ``_text_schema_is_current``), which encode the
  exact no-op conditions of ensure_vector_extension / ensure_text_search_extension.
- One pg0 integration test that runs the real migrate+reconcile flow, asserts the
  filters then report "nothing to do", drifts a tenant, and asserts the filters
  flag exactly that tenant.
"""

import asyncio

import pytest
from sqlalchemy import create_engine, text

from hindsight_api.config import HindsightConfig
from hindsight_api.migrations import (
    _text_schema_is_current,
    _TextIndexState,
    _vector_schema_is_current,
    filter_schemas_needing_text_search_reconcile,
    filter_schemas_needing_vector_reconcile,
    run_migrations_for_schemas,
)

# ---------------------------------------------------------------------------
# Pure decision logic — vector
# ---------------------------------------------------------------------------


def _vector_current(**overrides):
    kwargs = dict(
        existing_tables={"memory_units", "learnings"},
        embedding_index_ams={"memory_units": {"hnsw"}, "learnings": {"hnsw"}},
        has_per_bank_indexes=False,
        target_index_type="hnsw",
        uses_per_bank=True,
    )
    kwargs.update(overrides)
    return _vector_schema_is_current(**kwargs)


def test_vector_empty_schema_is_noop():
    # No expected tables yet (schema not provisioned) → ensure would touch nothing.
    assert _vector_current(existing_tables=set(), embedding_index_ams={}) is True


def test_vector_matching_global_indexes_are_current():
    assert _vector_current() is True


def test_vector_wrong_access_method_needs_reconcile():
    assert _vector_current(embedding_index_ams={"memory_units": {"vchordrq"}, "learnings": {"hnsw"}}) is False


def test_vector_mixed_access_methods_needs_reconcile():
    assert _vector_current(embedding_index_ams={"memory_units": {"hnsw", "vchordrq"}, "learnings": {"hnsw"}}) is False


def test_vector_per_bank_memory_units_without_global_is_current():
    # Per-bank backends carry no GLOBAL memory_units index once a bank exists;
    # the presence of per-bank indexes is what makes the reconcile a no-op.
    assert (
        _vector_current(
            embedding_index_ams={"learnings": {"hnsw"}},
            has_per_bank_indexes=True,
        )
        is True
    )


def test_vector_memory_units_without_any_index_needs_reconcile():
    # No global index AND no per-bank indexes → ensure would create the global one.
    assert (
        _vector_current(
            embedding_index_ams={"learnings": {"hnsw"}},
            has_per_bank_indexes=False,
        )
        is False
    )


def test_vector_non_memory_units_table_has_no_per_bank_fallback():
    # learnings always uses a global index; a missing one needs reconcile even
    # when per-bank memory_units indexes exist.
    assert (
        _vector_current(
            embedding_index_ams={"memory_units": {"hnsw"}},
            has_per_bank_indexes=True,
        )
        is False
    )


def test_vector_scann_backend_requires_global_memory_units_index():
    # scann does NOT use per-bank indexes, so a missing global index is not a no-op.
    assert (
        _vector_current(
            embedding_index_ams={"learnings": {"scann"}},
            has_per_bank_indexes=True,
            target_index_type="scann",
            uses_per_bank=False,
        )
        is False
    )


def test_vector_absent_optional_table_is_ignored():
    # pinned_reflections was renamed to reflections; if absent it must not block.
    assert (
        _vector_current(
            existing_tables={"memory_units"},
            embedding_index_ams={"memory_units": {"hnsw"}},
        )
        is True
    )


# ---------------------------------------------------------------------------
# Pure decision logic — text search
# ---------------------------------------------------------------------------


def _text_current(**overrides):
    kwargs = dict(
        existing_tables={"memory_units", "reflections"},
        column_types={"memory_units": "tsvector", "reflections": "tsvector"},
        index_states={
            "memory_units": _TextIndexState(am="gin", indexdef="CREATE INDEX ... USING gin (search_vector)"),
            "reflections": _TextIndexState(am="gin", indexdef="CREATE INDEX ... USING gin (search_vector)"),
        },
        target_column_type="tsvector",
        target_index_type="gin",
        want_pg_search=False,
    )
    kwargs.update(overrides)
    return _text_schema_is_current(**kwargs)


def test_text_empty_schema_is_noop():
    assert _text_current(existing_tables=set(), column_types={}, index_states={}) is True


def test_text_native_match_is_current():
    assert _text_current() is True


def test_text_column_type_mismatch_needs_reconcile():
    assert _text_current(column_types={"memory_units": "text", "reflections": "tsvector"}) is False


def test_text_index_access_method_mismatch_needs_reconcile():
    assert (
        _text_current(
            index_states={
                "memory_units": _TextIndexState(am="bm25", indexdef="..."),
                "reflections": _TextIndexState(am="gin", indexdef="..."),
            }
        )
        is False
    )


def test_text_missing_index_needs_reconcile():
    # memory_units has the right column type but no text-search index at all.
    assert (
        _text_current(
            existing_tables={"memory_units"},
            column_types={"memory_units": "tsvector"},
            index_states={},
        )
        is False
    )


def test_text_pg_textsearch_vs_pg_search_disambiguated_by_key_field():
    # Both register a bm25 access method on a text column; only pg_search uses the
    # key_field reloption. A pg_search index when pg_textsearch is configured must
    # still be flagged for reconcile.
    pg_search_idx = _TextIndexState(am="bm25", indexdef="CREATE INDEX ... USING bm25 (...) WITH (key_field='id')")
    assert (
        _text_schema_is_current(
            existing_tables={"memory_units"},
            column_types={"memory_units": "text"},
            index_states={"memory_units": pg_search_idx},
            target_column_type="text",
            target_index_type="bm25",
            want_pg_search=False,  # configured pg_textsearch
        )
        is False
    )


def test_text_pg_search_with_key_field_is_current():
    pg_search_idx = _TextIndexState(am="bm25", indexdef="CREATE INDEX ... USING bm25 (...) WITH (key_field='id')")
    assert (
        _text_schema_is_current(
            existing_tables={"memory_units"},
            column_types={"memory_units": "text"},
            index_states={"memory_units": pg_search_idx},
            target_column_type="text",
            target_index_type="bm25",
            want_pg_search=True,  # configured pg_search
        )
        is True
    )


def test_filters_short_circuit_on_empty_schema_list():
    # Must not touch the database when there is nothing to check.
    assert filter_schemas_needing_vector_reconcile("postgresql://unused/db", [], "pgvector") == []
    assert filter_schemas_needing_text_search_reconcile("postgresql://unused/db", [], "native") == []


# ---------------------------------------------------------------------------
# Integration: real migrate + reconcile against a dedicated pg0 instance
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reconcile_db_url():
    """A dedicated pg0 instance so this test controls its own schemas/indexes."""
    from hindsight_api.pg0 import EmbeddedPostgres

    pg0 = EmbeddedPostgres(name="hindsight-extfilter-test", port=5569)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(pg0.ensure_running())
    finally:
        loop.close()


def test_bulk_filters_skip_current_schemas_and_flag_drift(reconcile_db_url):
    url = reconcile_db_url
    config = HindsightConfig.from_env()
    vec = config.vector_extension
    txt = config.text_search_extension
    tok = config.text_search_extension_pg_search_tokenizer
    tenant = "tenant_recon_a"
    schemas = ["public", tenant]

    # Establish steady state: migrate + reconcile both schemas through the real
    # phase-1/phase-2 path. After this, nothing should need a reconcile.
    run_migrations_for_schemas(
        url,
        schemas,
        vector_extension=vec,
        text_search_extension=txt,
        pg_search_tokenizer=tok,
        ensure_extensions=True,
    )

    assert filter_schemas_needing_vector_reconcile(url, schemas, vec) == []
    assert filter_schemas_needing_text_search_reconcile(url, schemas, txt) == []

    # Drift ONLY the tenant: drop its memory_units embedding and text-search
    # indexes (by the same name patterns the filters key on). memory_units is the
    # one vector/text table the slim schema always has.
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            for name_like in ("%embedding%", "%text_search%"):
                index_names = conn.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = :schema AND tablename = 'memory_units' AND indexname LIKE :name_like"
                    ),
                    {"schema": tenant, "name_like": name_like},
                ).fetchall()
                for (index_name,) in index_names:
                    conn.execute(text(f'DROP INDEX IF EXISTS "{tenant}"."{index_name}"'))
            conn.commit()
    finally:
        engine.dispose()

    # The drifted tenant is now flagged; the untouched base schema still is not.
    assert filter_schemas_needing_vector_reconcile(url, schemas, vec) == [tenant]
    assert filter_schemas_needing_text_search_reconcile(url, schemas, txt) == [tenant]
