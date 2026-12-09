# prismaharvest (v1.0.0)

**Zero-dependency Python toolkit for multi-API bibliographic harvesting, one-hop OpenAlex citation snowballing, and rule-guarded deduplication.**

- **Author:** Alexander Kuznetsov, Ph.D. ([ORCID: 0009-0002-6652-3544](https://orcid.org/0009-0002-6652-3544))
- **Affiliation:** Center for Educational & Psychological Assessment (CEPA), 5 Steps Academy Private Limited, 143 East Coast Road, Singapore 428833
- **Correspondence:** alex@5steps.edu.sg
- **Software License:** MIT License (`LICENSE`)
- **Benchmark Data License:** CC-BY 4.0 for author-created specifications, synthetic benchmark datasets, and audit logs (`DATA_LICENSE.txt`); public bibliographic metadata retrieved from external APIs remain subject to upstream repository metadata terms
- **Requirements:** Python >= 3.9 (standard library only; zero external runtime packages or compiled extensions). Live API harvesting requires network access; local CSV/RIS deduplication (`prismaharvest dedup`) and all 50 unit tests execute offline.

## Core Capabilities

1. **Multi-API Query Translation, Entity Decoding, and Source Truncation Tracking:** Compiles declarative JSON concept blocks into parenthesized Boolean syntax across five paginated scholarly APIs (**OpenAlex**, **Europe PMC [PubMed/MEDLINE]**, **Semantic Scholar Bulk Graph**, **IES ERIC**, and **arXiv Atom**) and executes relevance-ranked phrase subqueries (top 100 rows per subquery, logging `message.total-results` per subquery) against **Crossref REST**. Decodes HTML character entities (`html.unescape`) and strips inline formatting tags (`<i>`, `<sup>`, `<sub>`, `<b>`, `<em>`, `<strong>`) on titles and on each individual author token *before* semicolon joining (preventing ERIC entity semicolons such as `Ay&#x015F;e` from splitting names). Parses Europe PMC `authorString` fields into semicolon-delimited individual authors, propagates OpenAlex list-endpoint `is_authors_truncated` flags (`authorships` capped at 100 listed authors on `/works?...`), and separates literal upstream `"et al."` tokens from RIS `AU` fields into `authors_truncated = "True"` (CSV) and `N1  - Upstream author list truncated in source metadata` (RIS).
2. **One-Hop Bidirectional OpenAlex Citation Snowballing:** Resolves seed DOIs via `http_get_bytes_logged()`, persisting per-seed `http_status` and `retries_used` in `seed_snowball_audit.csv` both on success and when retries are exhausted (`Retry-After` directives honored up to 600 s; computed exponential backoff capped at 60 s). Retrieves backward reference lists in 50-ID batches without a publication-year cutoff (separating confirmed unindexed OpenAlex stubs from network chunk errors) and paginates topically filtered forward citing works up to `max_forward_snowball_pages`. Unmeasured citation counts remain blank (`""`) rather than `0`, resolved seeds retain `http_status = 200` if citation-count queries fail, and retry-exhausted failures in any substage (`seed_lookup`, `seed_count`, `backward`, or `forward`) propagate uniformly to `harvest_incomplete_status.json` (`status = "incomplete_error"`, `failed_stage = "seed_snowball:<substage>"`) with non-zero exit.
3. **Rule-Guarded Deterministic Deduplication (`deduplicate_records`):** For structured DOI fields, `normalize_doi()` strips optional URL or `doi:` prefixes, converts characters to lowercase, and verifies a `10.` registrant prefix followed by `/` and a non-whitespace suffix without stripping trailing suffix punctuation (for example, in `10.82954/jsp.2026.1202150.` the trailing period is part of the registered DataCite identifier and is preserved across CSV and RIS exports). Collapses exact DOI, exact 6-to-8-digit IES ERIC (`ED`/`EJ`), and title-year duplicates (`|delta_year| <= 1`) while enforcing four safeguards (S1–S4) uniformly across all three stages:
   - **S1:** Distinct normalized DOIs never merge (including transitively after metadata backfill).
   - **S2:** Distinct valid 6-to-8-digit ERIC accessions never merge.
   - **S3:** Discourse or post-publication notice wrappers (`Commentary`, `Critique`, `Reply`, `Correction`, `Corrigendum`, `Erratum`, `Retraction`, etc.) never merge with unprefixed primary works, even under a shared DOI or ERIC accession.
   - **S4:** Conflicting or asymmetric Arabic/Roman structural part designators (`Part I` = `Part 1`, `Part XI` != `Part XII`, `Wave 1` != `Wave 2`, base title != `Part 2`) and conflicting non-year numerals never merge, with merged clusters accumulating non-year numeric tokens.
   - **Pre-Pass Conflict Isolation, Complementary Exact-ID Field Backfill, and Order-Sensitivity Scope:** Before sequential title comparisons, exact-DOI and exact-ERIC groups are partitioned into S1–S4 cliques, isolating single- and cross-identifier untitled bridges (such as a DOI match to a primary article paired with an ERIC match to its correction or another structural part) and numeral-free base-title bridges across all six permutations (`ambiguous_candidates_skipped` exported in CSV), while iteratively propagating consistent publication years, titles, numeric tokens, and partner identifiers within unambiguous exact-ID clusters. Because title-year clustering runs in a single pass without revisiting earlier title comparisons, output counts can still depend on input order across multi-record fuzzy similarity chains bridging across `fuzzy_threshold` or multi-hop title-to-ID chains outside exact-ID groups. When duplicate records merge, empty fields are backfilled and compatible author lists retain the longer author list together with its own `authors_truncated` flag across both input orders.
4. **Uniform CR-Safe UTF-8/LF Export, RIS Note Precision, and PRISMA 2020 Ledger Verification:** `write_csv_dicts_utf8_lf()` explicitly quotes CSV cells containing commas, double quotes, line feeds (`\n`), or bare carriage returns (`\r`) across Python 3.9–3.13, and all CSV, RIS, and JSON outputs use UTF-8 with explicit LF (`\n`) record terminators so SHA-256 checksums match byte-for-byte across Windows, macOS, and Linux. Maps external CSV primary identifier columns (`id`, `record_id`, `uid`, Scopus `EID` / `Scopus EID`, Web of Science `UT` / `UT (Unique WOS ID)` / `Unique-ID`, and `PMID` / `PubMed ID`) automatically when `id` is absent; preserves multi-line RIS `AB`/`TI`/`AU` continuations, dual `ID` + external `AN` identifiers (`ID  - EJ1234567` alongside `AN  - WOS:0000123`), and RIS specification `TY` mappings (`CPAPER`, `CONF`, `DATA`, `ENCYC`, `GEN`, `JOUR`, `RPRT`, `UNPB`, `BOOK`, `CHAP`, `THES`). On RIS import, only `prismaharvest`'s canonical `N1` truncation note and explicit positive author-truncation statements set `authors_truncated = "True"`, ignoring negated notes (`Author list not truncated.`) and abstract notes (`Abstract truncated by author.`). Post-screening flow conservation across integer counts is verified via `reconcile_prisma_ledger()` (`require_study_id=True` by default).

## Installation and Verification

```bash
pip install .
python -W error -m unittest discover -s tests -v
```

## Command-Line Usage

```bash
# 1. Run multi-API harvesting + one-hop citation snowballing + rule-guarded deduplication (requires network access):
prismaharvest harvest \
  --spec examples/use_case_1_invariance/invariance_search_spec.json \
  --out-dir ./harvest_output

# 2. Deduplicate external RIS or CSV exports offline (e.g., from APA PsycINFO, Scopus, Web of Science, PubMed):
prismaharvest dedup psycinfo_export.ris scopus_export.csv \
  --output merged_deduped.ris \
  --threshold 0.92 \
  --audit-log duplicates_audit_log.json
```

## Reproducing Article Benchmarks Offline

- **Use Case 1 (`examples/use_case_1_invariance/`):** Unedited single-command live harvest executed `2026-12-09T00:02:35Z` (`run_id = 20261209T000235Z_905b7ad8`; `1,042` raw records in `raw_records.csv` -> `87` duplicates removed in `duplicates_audit_log.json` -> `955` retained bibliographic records in `deduped_records.csv` and `deduped_records.ris`). Byte-identical offline CLI reproduction across Linux, macOS, and Windows newline defaults is verified automatically by `test_16`, `test_35`, and `test_44`.
- **Use Case 2 (`examples/use_case_2_adversarial_dedup/`):** 240-record synthetic benchmark (130 records assigned synthetic test DOIs under Crossref's `10.5555` test prefix [`10.5555/synth.uc2.*`] and 110 without DOIs, with `SYNTH_OA_*`, `SYNTH_EPMC_*`, and `SYNTH_LOCAL_*` in the `id` column and format-conforming local test ERIC strings `ED990101`–`ED990205` and `EJ9990001`–`EJ9991020`):
  ```bash
  python examples/use_case_2_adversarial_dedup/run_adversarial_benchmark.py
  ```
- **10,000-Record Memory and Runtime Measurement (`examples/benchmark_memory_10k.py`, Unix RSS via `resource` with cross-platform `tracemalloc`):**
  ```bash
  python examples/benchmark_memory_10k.py
  ```
