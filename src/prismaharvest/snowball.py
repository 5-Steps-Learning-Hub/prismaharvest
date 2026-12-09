"""One-hop bidirectional (forward + backward) OpenAlex citation snowballing with per-seed audit."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Set, Tuple
import urllib.error
import urllib.parse

from .dedup import clean_upstream_text, normalize_doi, sanitize_author_tokens
from .http_client import http_get_bytes_logged, http_get_json
from .query import SearchSpec


def _pack_snow_authors(
    authorships: List[Dict[str, object]], upstream_truncated: bool = False
) -> Tuple[str, str]:
    raw_names = [
        str((a.get("author") or {}).get("display_name") or "")
        for a in authorships
        if (a.get("author") or {}).get("display_name")
    ]
    cleaned, saw_etal = sanitize_author_tokens(raw_names)
    return "; ".join(cleaned), ("True" if (upstream_truncated or saw_etal) else "")


def _attach_partial_and_raise(
    exc: Exception,
    substage: str,
    records: List[Dict[str, object]],
    seed_audit_rows: List[Dict[str, object]],
) -> None:
    """Attach partial snowball records and seed audit rows to the exception before propagating to CLI."""
    setattr(exc, "prismaharvest_failed_stage", f"seed_snowball:{substage}")
    setattr(exc, "prismaharvest_partial_records", list(records))
    setattr(exc, "prismaharvest_seed_audit", list(seed_audit_rows))
    raise exc


def harvest_seed_snowball(
    spec: SearchSpec,
    max_forward_pages: Optional[int] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, object], List[Dict[str, object]]]:
    """Resolve seed DOIs and harvest one-hop backward references and forward citing works."""
    eff_max_fwd_pages = max_forward_pages if max_forward_pages is not None else spec.max_forward_snowball_pages
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    records: List[Dict[str, object]] = []
    resolved_seeds: List[str] = []
    referenced_ids: Set[str] = set()
    seed_audit_rows: List[Dict[str, object]] = []
    fwd_query = spec.forward_snowball_filter.strip()

    for idx, seed_entry in enumerate(spec.seed_dois, start=1):
        seed_code = seed_entry.get("seed_id") or f"SEED-{idx:02d}"
        label = seed_entry.get("label") or seed_code
        vdoi = normalize_doi(seed_entry.get("doi", ""))
        if not vdoi:
            err = ValueError(f"Empty or malformed seed DOI for {seed_code}: {seed_entry.get('doi')!r}")
            seed_audit_rows.append({
                "seed_id": seed_code,
                "label": label,
                "doi": str(seed_entry.get("doi") or ""),
                "http_status": 0,
                "retries_used": 0,
                "error_message": f"ValueError: {err}",
                "openalex_id": "",
                "resolved_year": "",
                "resolved_title": "",
                "backward_refs_count": "",
                "total_openalex_citations": "",
                "forward_filtered_citations": "",
            })
            _attach_partial_and_raise(err, "seed_lookup", records, seed_audit_rows)

        q_params: Dict[str, object] = {
            "select": "id,doi,display_name,publication_year,type,authorships,is_authors_truncated,referenced_works,cited_by_count"
        }
        if api_key:
            q_params["api_key"] = api_key
        url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(vdoi)}?{urllib.parse.urlencode(q_params)}"

        http_status = 0
        retries_used = 0
        oid = ""
        r_title = ""
        r_year: object = ""
        b_refs_count: object = ""
        cited_by_total: object = ""
        fwd_filtered_count: object = ""

        # Step 1a: Resolve seed DOI entity on OpenAlex
        try:
            raw_b, http_status, retries_used = http_get_bytes_logged(
                url, timeout=25, max_retries=3, polite_mailto=spec.polite_mailto
            )
            w = json.loads(raw_b.decode("utf-8", errors="replace"))
            oid = str(w.get("id") or "")
            r_title = clean_upstream_text(w.get("display_name") or "")
            r_year = w.get("publication_year") if w.get("publication_year") is not None else ""
            ref_works = w.get("referenced_works") or []
            b_refs_count = len(ref_works)
            cited_by_total = int(w.get("cited_by_count") or 0)
            au_str, au_trunc = _pack_snow_authors(
                w.get("authorships") or [],
                upstream_truncated=bool(w.get("is_authors_truncated")),
            )
        except urllib.error.HTTPError as err:
            err_retries = int(getattr(err, "prismaharvest_retries_used", retries_used))
            seed_audit_rows.append({
                "seed_id": seed_code,
                "label": label,
                "doi": vdoi,
                "http_status": int(err.code),
                "retries_used": err_retries,
                "error_message": f"HTTPError {err.code}: {err.reason}",
                "openalex_id": "",
                "resolved_year": "",
                "resolved_title": "",
                "backward_refs_count": "",
                "total_openalex_citations": "",
                "forward_filtered_citations": "",
            })
            _attach_partial_and_raise(err, "seed_lookup", records, seed_audit_rows)
        except Exception as err:
            err_retries = int(getattr(err, "prismaharvest_retries_used", retries_used))
            seed_audit_rows.append({
                "seed_id": seed_code,
                "label": label,
                "doi": vdoi,
                "http_status": -1,
                "retries_used": err_retries,
                "error_message": f"{type(err).__name__}: {err}",
                "openalex_id": "",
                "resolved_year": "",
                "resolved_title": "",
                "backward_refs_count": "",
                "total_openalex_citations": "",
                "forward_filtered_citations": "",
            })
            _attach_partial_and_raise(err, "seed_lookup", records, seed_audit_rows)

        if oid:
            short_id = oid.rsplit("/", 1)[-1]
            resolved_seeds.append(short_id)
            seed_rec: Dict[str, object] = {
                "source": "Seed+Snowball",
                "snowball_direction": "seed",
                "id": oid,
                "eric_id": "",
                "doi": normalize_doi(w.get("doi")) or vdoi,
                "title": r_title,
                "year": r_year if r_year != "" else None,
                "authors": au_str,
                "record_type": w.get("type") or "article",
            }
            if au_trunc:
                seed_rec["authors_truncated"] = au_trunc
            records.append(seed_rec)
            for ref_url in ref_works:
                referenced_ids.add(ref_url.rsplit("/", 1)[-1])

            # Step 1b: Query per-seed filtered forward citation count (preserving seed http_status=200 if this fails)
            cnt_params: Dict[str, object] = {
                "filter": f"cites:{short_id},publication_year:{spec.year_start}-{spec.year_end}",
                "per-page": 1,
                "select": "id",
            }
            if fwd_query:
                cnt_params["search"] = fwd_query
            if api_key:
                cnt_params["api_key"] = api_key
            try:
                cnt_data = http_get_json(
                    f"https://api.openalex.org/works?{urllib.parse.urlencode(cnt_params)}",
                    polite_mailto=spec.polite_mailto,
                )
                fwd_filtered_count = int(cnt_data.get("meta", {}).get("count", 0))
            except Exception as err:
                seed_audit_rows.append({
                    "seed_id": seed_code,
                    "label": label,
                    "doi": vdoi,
                    "http_status": http_status,
                    "retries_used": retries_used,
                    "error_message": f"forward_count_query_failed: {type(err).__name__}: {err}",
                    "openalex_id": oid,
                    "resolved_year": r_year,
                    "resolved_title": r_title,
                    "backward_refs_count": b_refs_count,
                    "total_openalex_citations": cited_by_total,
                    "forward_filtered_citations": "",
                })
                _attach_partial_and_raise(err, "seed_count", records, seed_audit_rows)

        seed_audit_rows.append({
            "seed_id": seed_code,
            "label": label,
            "doi": vdoi,
            "http_status": http_status,
            "retries_used": retries_used,
            "error_message": "",
            "openalex_id": oid,
            "resolved_year": r_year,
            "resolved_title": r_title,
            "backward_refs_count": b_refs_count,
            "total_openalex_citations": cited_by_total,
            "forward_filtered_citations": fwd_filtered_count,
        })
        time.sleep(0.12)

    # Step 2: Paginate combined forward citing works
    fwd_reported = 0
    fwd_retrieved = 0
    fwd_pages = 0
    fwd_stop_reason = "no_resolved_seeds"
    if resolved_seeds:
        cite_filter = f"cites:{'|'.join(resolved_seeds)},publication_year:{spec.year_start}-{spec.year_end}"
        for page in range(1, eff_max_fwd_pages + 1):
            f_params: Dict[str, object] = {
                "filter": cite_filter,
                "per-page": 100,
                "page": page,
                "select": "id,doi,display_name,publication_year,type,authorships,is_authors_truncated",
            }
            if fwd_query:
                f_params["search"] = fwd_query
            if api_key:
                f_params["api_key"] = api_key
            try:
                data = http_get_json(
                    f"https://api.openalex.org/works?{urllib.parse.urlencode(f_params)}",
                    polite_mailto=spec.polite_mailto,
                )
            except Exception as err:
                _attach_partial_and_raise(err, "forward", records, seed_audit_rows)

            if fwd_pages == 0:
                fwd_reported = int(data.get("meta", {}).get("count", 0))
            batch = data.get("results", [])
            if not batch:
                fwd_stop_reason = "exhausted_all_results"
                break
            for it in batch:
                au_str, au_trunc = _pack_snow_authors(
                    it.get("authorships") or [],
                    upstream_truncated=bool(it.get("is_authors_truncated")),
                )
                fwd_rec: Dict[str, object] = {
                    "source": "Seed+Snowball",
                    "snowball_direction": "forward_citing",
                    "id": it.get("id", ""),
                    "eric_id": "",
                    "doi": normalize_doi(it.get("doi")),
                    "title": clean_upstream_text(it.get("display_name") or ""),
                    "year": it.get("publication_year"),
                    "authors": au_str,
                    "record_type": it.get("type") or "article",
                }
                if au_trunc:
                    fwd_rec["authors_truncated"] = au_trunc
                records.append(fwd_rec)
                fwd_retrieved += 1
            fwd_pages += 1
            if fwd_retrieved >= fwd_reported or len(batch) < 100:
                fwd_stop_reason = "exhausted_all_results"
                break
            fwd_stop_reason = f"reached_max_forward_snowball_pages({eff_max_fwd_pages})"
            time.sleep(0.15)

    # Step 3: Retrieve backward referenced works in 50-ID batches
    ref_list = sorted(referenced_ids)
    bwd_retrieved = 0
    bwd_unindexed_ids: List[str] = []
    for i in range(0, len(ref_list), 50):
        chunk = ref_list[i : i + 50]
        b_params: Dict[str, object] = {
            "filter": f"openalex_id:{'|'.join(chunk)}",
            "per-page": 50,
            "select": "id,doi,display_name,publication_year,type,authorships,is_authors_truncated",
        }
        if api_key:
            b_params["api_key"] = api_key
        try:
            data = http_get_json(
                f"https://api.openalex.org/works?{urllib.parse.urlencode(b_params)}",
                polite_mailto=spec.polite_mailto,
            )
        except Exception as err:
            _attach_partial_and_raise(err, "backward", records, seed_audit_rows)

        returned_short_ids: Set[str] = set()
        for it in data.get("results", []):
            full_oid = str(it.get("id") or "")
            if full_oid:
                returned_short_ids.add(full_oid.rsplit("/", 1)[-1])
            au_str, au_trunc = _pack_snow_authors(
                it.get("authorships") or [],
                upstream_truncated=bool(it.get("is_authors_truncated")),
            )
            bwd_rec: Dict[str, object] = {
                "source": "Seed+Snowball",
                "snowball_direction": "backward_reference",
                "id": full_oid,
                "eric_id": "",
                "doi": normalize_doi(it.get("doi")),
                "title": clean_upstream_text(it.get("display_name") or ""),
                "year": it.get("publication_year"),
                "authors": au_str,
                "record_type": it.get("type") or "article",
            }
            if au_trunc:
                bwd_rec["authors_truncated"] = au_trunc
            records.append(bwd_rec)
            bwd_retrieved += 1
        for req_id in chunk:
            if req_id not in returned_short_ids:
                bwd_unindexed_ids.append(req_id)
        time.sleep(0.12)

    meta: Dict[str, object] = {
        "database": "OpenAlex 1-Hop Bidirectional Citation Snowball",
        "seeds_submitted": len(spec.seed_dois),
        "seeds_resolved": len(resolved_seeds),
        "forward_query_filter": fwd_query,
        "forward_year_window": f"{spec.year_start}-{spec.year_end}",
        "max_forward_snowball_pages": eff_max_fwd_pages,
        "forward_reported_citing_works": fwd_reported,
        "forward_retrieved_citing_works": fwd_retrieved,
        "forward_pages_fetched": fwd_pages,
        "forward_stop_reason": fwd_stop_reason,
        "backward_year_window": "unrestricted (full seed reference lists)",
        "backward_unique_referenced_ids": len(referenced_ids),
        "backward_retrieved_works": bwd_retrieved,
        "backward_unindexed_stub_ids": len(bwd_unindexed_ids),
        "backward_unindexed_stub_id_list": bwd_unindexed_ids,
        "backward_failed_chunk_ids_count": 0,
        "backward_chunk_errors": [],
        "retrieved_raw": len(records),
    }
    return records, meta, seed_audit_rows
