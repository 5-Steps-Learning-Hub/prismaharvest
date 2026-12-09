"""prismaharvest: Zero-dependency multi-API PRISMA 2020 & PRISMA-S toolkit."""
from __future__ import annotations

__version__ = "1.0.0"

from .query import SearchSpec, build_canonical_boolean, build_s2_bulk_query, build_arxiv_query
from .dedup import (
    clean_upstream_text,
    sanitize_author_tokens,
    normalize_doi,
    normalize_title,
    extract_eric_id,
    has_wrapper_prefix,
    deduplicate_records,
    naive_fuzzy_deduplicate,
)
from .harvesters import (
    parse_europe_pmc_author_string,
    harvest_openalex,
    harvest_crossref,
    harvest_europe_pmc,
    harvest_semantic_scholar_bulk,
    harvest_eric,
    harvest_arxiv,
    run_multi_api_harvest,
)
from .snowball import harvest_seed_snowball
from .ledger import reconcile_prisma_ledger, compute_sha256
from .exporters import export_csv, export_ris, read_ris_or_csv, write_utf8_lf

__all__ = [
    "__version__",
    "SearchSpec",
    "build_canonical_boolean",
    "build_s2_bulk_query",
    "build_arxiv_query",
    "clean_upstream_text",
    "sanitize_author_tokens",
    "normalize_doi",
    "normalize_title",
    "extract_eric_id",
    "has_wrapper_prefix",
    "deduplicate_records",
    "naive_fuzzy_deduplicate",
    "parse_europe_pmc_author_string",
    "harvest_openalex",
    "harvest_crossref",
    "harvest_europe_pmc",
    "harvest_semantic_scholar_bulk",
    "harvest_eric",
    "harvest_arxiv",
    "run_multi_api_harvest",
    "harvest_seed_snowball",
    "reconcile_prisma_ledger",
    "compute_sha256",
    "export_csv",
    "export_ris",
    "read_ris_or_csv",
    "write_utf8_lf",
]
