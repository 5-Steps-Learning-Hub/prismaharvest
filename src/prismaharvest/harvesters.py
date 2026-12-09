"""Paginated bibliographic harvesters across six open scholarly APIs."""
from __future__ import annotations

import os
import re
import time
from typing import Callable, Dict, List, Sequence, Tuple
import urllib.parse
import xml.etree.ElementTree as ET

from .dedup import clean_upstream_text, extract_eric_id, normalize_doi, sanitize_author_tokens
from .http_client import http_get_bytes_logged, http_get_json
from .query import (
    SearchSpec,
    build_arxiv_query,
    build_canonical_boolean,
    build_default_crossref_subqueries,
    build_s2_bulk_query,
)

_AUTHOR_SUFFIXES = frozenset({"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "2nd", "3rd", "4th"})


def _pack_authors(raw_tokens: Sequence[str], upstream_truncated: bool = False) -> Tuple[str, str]:
    """Decode HTML entities per author token, strip 'et al.' markers, and return (authors_str, truncated_flag)."""
    cleaned, saw_etal = sanitize_author_tokens(raw_tokens)
    return "; ".join(cleaned), ("True" if (upstream_truncated or saw_etal) else "")


def _attach_partial_provider_records(exc: Exception, records: List[Dict[str, object]]) -> None:
    """Attach already-collected pages from an in-progress provider before re-raising a pagination failure."""
    if records and not getattr(exc, "prismaharvest_partial_records", None):
        setattr(exc, "prismaharvest_partial_records", list(records))


def parse_europe_pmc_author_string(author_str: str) -> str:
    """Convert Europe PMC comma-delimited 'Surname Initials, Surname2 Initials2.' into '; '-delimited names."""
    raw = clean_upstream_text(author_str).strip()
    if not raw:
        return ""
    if ";" in raw:
        parts = [part.strip().rstrip(".") for part in raw.split(";") if part.strip()]
        cleaned, _ = sanitize_author_tokens(parts)
        return "; ".join(cleaned)
    stripped = raw[:-1].strip() if raw.endswith(".") else raw
    tokens = [tok.strip() for tok in stripped.split(",") if tok.strip()]
    merged: List[str] = []
    for tok in tokens:
        if merged and tok.lower() in _AUTHOR_SUFFIXES:
            merged[-1] = f"{merged[-1]} {tok.rstrip('.')}"
        else:
            merged.append(tok)
    cleaned, _ = sanitize_author_tokens(merged)
    return "; ".join(cleaned)


def _parse_europe_pmc_authors_with_flag(author_str: str) -> Tuple[str, str]:
    raw = clean_upstream_text(author_str).strip()
    if not raw:
        return "", ""
    if ";" in raw:
        parts = [part.strip().rstrip(".") for part in raw.split(";") if part.strip()]
        return _pack_authors(parts)
    stripped = raw[:-1].strip() if raw.endswith(".") else raw
    tokens = [tok.strip() for tok in stripped.split(",") if tok.strip()]
    merged: List[str] = []
    for tok in tokens:
        if merged and tok.lower() in _AUTHOR_SUFFIXES:
            merged[-1] = f"{merged[-1]} {tok.rstrip('.')}"
        else:
            merged.append(tok)
    return _pack_authors(merged)


def _select_europe_pmc_pubtype(raw_pubtype: str) -> str:
    """Select primary publication type from semicolon-delimited Europe PMC pubType metadata."""
    parts = [p.strip() for p in (raw_pubtype or "").split(";") if p.strip()]
    for p in parts:
        if not p.lower().startswith("research support"):
            return p
    return parts[0] if parts else "article"


def harvest_openalex(spec: SearchSpec) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    q = build_canonical_boolean(spec.concept_blocks)
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    records: List[Dict[str, object]] = []
    total_reported = 0
    pages = 0
    stop_reason = "not_started"
    try:
        for page in range(1, spec.max_pages_per_api + 1):
            params: Dict[str, object] = {
                "search": q,
                "filter": f"publication_year:{spec.year_start}-{spec.year_end}",
                "per-page": 100,
                "page": page,
                "select": "id,doi,display_name,publication_year,type,authorships,is_authors_truncated",
            }
            if api_key:
                params["api_key"] = api_key
            url = f"https://api.openalex.org/works?{urllib.parse.urlencode(params)}"
            data = http_get_json(url, polite_mailto=spec.polite_mailto)
            if pages == 0:
                total_reported = int(data.get("meta", {}).get("count", 0))
            batch = data.get("results", [])
            if not batch:
                stop_reason = "exhausted_all_results"
                break
            for item in batch:
                au_raw = [
                    (a.get("author") or {}).get("display_name", "")
                    for a in (item.get("authorships") or [])
                    if (a.get("author") or {}).get("display_name")
                ]
                au_str, au_trunc = _pack_authors(
                    au_raw, upstream_truncated=bool(item.get("is_authors_truncated"))
                )
                rec_obj: Dict[str, object] = {
                    "source": "OpenAlex",
                    "id": item.get("id", ""),
                    "eric_id": "",
                    "doi": normalize_doi(item.get("doi")),
                    "title": clean_upstream_text(item.get("display_name") or ""),
                    "year": item.get("publication_year"),
                    "authors": au_str,
                    "record_type": item.get("type") or "article",
                }
                if au_trunc:
                    rec_obj["authors_truncated"] = au_trunc
                records.append(rec_obj)
            pages += 1
            if len(records) >= total_reported or len(batch) < 100:
                stop_reason = "exhausted_all_results"
                break
            stop_reason = f"reached_max_pages_per_api({spec.max_pages_per_api})"
            time.sleep(0.15)
    except Exception as exc:
        _attach_partial_provider_records(exc, records)
        raise
    meta = {
        "database": "OpenAlex",
        "endpoint": "https://api.openalex.org/works",
        "query_string": q,
        "filters": f"publication_year:{spec.year_start}-{spec.year_end},per-page=100",
        "total_reported": total_reported,
        "retrieved_raw": len(records),
        "pages_fetched": pages,
        "stop_reason": stop_reason,
    }
    return records, meta


def harvest_crossref(spec: SearchSpec) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    subqueries = spec.crossref_subqueries or build_default_crossref_subqueries(spec.concept_blocks)
    records: List[Dict[str, object]] = []
    per_sq_retrieved: Dict[str, int] = {}
    per_sq_reported: Dict[str, int] = {}
    try:
        for sq in subqueries:
            params = urllib.parse.urlencode({
                "query.bibliographic": sq,
                "filter": f"from-pub-date:{spec.year_start}-01-01,until-pub-date:{spec.year_end}-12-31",
                "rows": 100,
                "select": "DOI,title,issued,published-print,published-online,author,type",
            })
            url = f"https://api.crossref.org/works?{params}"
            data = http_get_json(url, polite_mailto=spec.polite_mailto)
            msg = data.get("message", {})
            items = msg.get("items", [])
            sq_reported = int(msg.get("total-results", len(items)))
            per_sq_retrieved[sq] = len(items)
            per_sq_reported[sq] = sq_reported
            for it in items:
                titles = it.get("title") or [""]
                yr = None
                for k in ("issued", "published-print", "published-online"):
                    dp = (it.get(k) or {}).get("date-parts", [[None]])
                    if dp and dp[0] and dp[0][0]:
                        yr = dp[0][0]
                        break
                au_raw = []
                for au in (it.get("author") or []):
                    fam = clean_upstream_text(au.get("family") or "").strip()
                    giv = clean_upstream_text(au.get("given") or "").strip()
                    corp = clean_upstream_text(au.get("name") or "").strip()
                    if fam and giv:
                        au_raw.append(f"{fam}, {giv}")
                    elif fam or giv:
                        au_raw.append(fam or giv)
                    elif corp:
                        au_raw.append(corp)
                au_str, au_trunc = _pack_authors(au_raw)
                rec_obj: Dict[str, object] = {
                    "source": "Crossref",
                    "id": normalize_doi(it.get("DOI")),
                    "eric_id": "",
                    "doi": normalize_doi(it.get("DOI")),
                    "title": clean_upstream_text(titles[0] if titles else ""),
                    "year": yr,
                    "authors": au_str,
                    "record_type": it.get("type") or "journal-article",
                }
                if au_trunc:
                    rec_obj["authors_truncated"] = au_trunc
                records.append(rec_obj)
            time.sleep(0.15)
    except Exception as exc:
        _attach_partial_provider_records(exc, records)
        raise
    meta = {
        "database": "Crossref REST API",
        "endpoint": "https://api.crossref.org/works",
        "query_string": "; ".join(subqueries),
        "subqueries": per_sq_retrieved,
        "subqueries_total_reported": per_sq_reported,
        "filters": f"from-pub-date:{spec.year_start}-01-01,until-pub-date:{spec.year_end}-12-31,rows=100_per_subquery",
        "total_reported": sum(per_sq_reported.values()),
        "total_reported_note": "Sum of Crossref message.total-results across relevance-ranked phrase subqueries (top 100 rows retrieved per subquery).",
        "retrieved_raw": len(records),
        "pages_fetched": len(subqueries),
        "stop_reason": "top_100_rows_per_subquery_cap",
    }
    return records, meta


def harvest_europe_pmc(spec: SearchSpec) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    base_q = build_canonical_boolean(spec.concept_blocks)
    q = f"({base_q}) AND (FIRST_PDATE:[{spec.year_start}-01-01 TO {spec.year_end}-12-31])"
    records: List[Dict[str, object]] = []
    cursor = "*"
    total_reported = 0
    pages = 0
    stop_reason = "not_started"
    try:
        while cursor and pages < spec.max_pages_per_api:
            params = urllib.parse.urlencode({
                "query": q,
                "pageSize": 100,
                "cursorMark": cursor,
                "format": "json",
                "resultType": "lite",
            })
            url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}"
            data = http_get_json(url, polite_mailto=spec.polite_mailto)
            if pages == 0:
                total_reported = int(data.get("hitCount", 0))
            items = data.get("resultList", {}).get("result", [])
            if not items:
                stop_reason = "exhausted_all_results"
                break
            for it in items:
                structured_authors = (it.get("authorList") or {}).get("author") or []
                if structured_authors:
                    au_names = [
                        str(a.get("fullName") or a.get("collectiveName") or "")
                        for a in structured_authors
                        if str(a.get("fullName") or a.get("collectiveName") or "").strip()
                    ]
                    authors_formatted, au_trunc = _pack_authors(au_names)
                else:
                    authors_formatted, au_trunc = _parse_europe_pmc_authors_with_flag(str(it.get("authorString") or ""))
                rec_obj: Dict[str, object] = {
                    "source": "Europe PMC",
                    "id": it.get("id", ""),
                    "eric_id": "",
                    "doi": normalize_doi(it.get("doi")),
                    "title": clean_upstream_text(it.get("title") or ""),
                    "year": it.get("pubYear"),
                    "authors": authors_formatted,
                    "record_type": _select_europe_pmc_pubtype(str(it.get("pubType") or "article")),
                }
                if au_trunc:
                    rec_obj["authors_truncated"] = au_trunc
                records.append(rec_obj)
            next_c = data.get("nextCursorMark")
            pages += 1
            if not next_c or next_c == cursor or len(records) >= total_reported:
                stop_reason = "exhausted_all_results"
                break
            cursor = next_c
            stop_reason = f"reached_max_pages_per_api({spec.max_pages_per_api})"
            time.sleep(0.15)
    except Exception as exc:
        _attach_partial_provider_records(exc, records)
        raise
    meta = {
        "database": "Europe PMC (PubMed/MEDLINE)",
        "endpoint": "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        "query_string": q,
        "filters": f"FIRST_PDATE:[{spec.year_start}-01-01 TO {spec.year_end}-12-31]",
        "total_reported": total_reported,
        "retrieved_raw": len(records),
        "pages_fetched": pages,
        "stop_reason": stop_reason,
    }
    return records, meta


def harvest_semantic_scholar_bulk(spec: SearchSpec) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    q = build_s2_bulk_query(spec.concept_blocks)
    records: List[Dict[str, object]] = []
    token = None
    total_reported = 0
    pages = 0
    stop_reason = "not_started"
    try:
        while pages < spec.max_pages_per_api:
            params_dict: Dict[str, object] = {
                "query": q,
                "year": f"{spec.year_start}-{spec.year_end}",
                "fields": "paperId,title,year,externalIds,authors,publicationTypes",
            }
            if token:
                params_dict["token"] = token
            url = f"https://api.semanticscholar.org/graph/v1/paper/search/bulk?{urllib.parse.urlencode(params_dict)}"
            data = http_get_json(url, polite_mailto=spec.polite_mailto)
            if pages == 0:
                total_reported = int(data.get("total", 0))
            batch = data.get("data", [])
            if not batch:
                stop_reason = "exhausted_all_results"
                break
            for it in batch:
                ext = it.get("externalIds") or {}
                au_raw = [a.get("name", "") for a in (it.get("authors") or []) if a.get("name")]
                au_str, au_trunc = _pack_authors(au_raw)
                ptypes = it.get("publicationTypes") or ["article"]
                rec_obj: Dict[str, object] = {
                    "source": "Semantic Scholar",
                    "id": it.get("paperId", ""),
                    "eric_id": "",
                    "doi": normalize_doi(ext.get("DOI")),
                    "title": clean_upstream_text(it.get("title") or ""),
                    "year": it.get("year"),
                    "authors": au_str,
                    "record_type": ptypes[0] if ptypes else "article",
                }
                if au_trunc:
                    rec_obj["authors_truncated"] = au_trunc
                records.append(rec_obj)
            token = data.get("token")
            pages += 1
            if not token or len(records) >= total_reported:
                stop_reason = "exhausted_all_results"
                break
            stop_reason = f"reached_max_pages_per_api({spec.max_pages_per_api})"
            time.sleep(0.6)
    except Exception as exc:
        _attach_partial_provider_records(exc, records)
        raise
    meta: Dict[str, object] = {
        "database": "Semantic Scholar Bulk Graph API",
        "endpoint": "https://api.semanticscholar.org/graph/v1/paper/search/bulk",
        "query_string": q,
        "filters": f"year={spec.year_start}-{spec.year_end}",
        "total_reported": total_reported,
        "retrieved_raw": len(records),
        "pages_fetched": pages,
        "stop_reason": stop_reason,
    }
    return records, meta


def harvest_eric(spec: SearchSpec) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    q = build_canonical_boolean(spec.concept_blocks)
    records: List[Dict[str, object]] = []
    start = 0
    rows = 100
    total_reported = 0
    fetched_unfiltered = 0
    pages = 0
    stop_reason = "not_started"
    try:
        while pages < spec.max_pages_per_api:
            params = urllib.parse.urlencode({
                "search": q,
                "rows": rows,
                "start": start,
                "format": "json",
            })
            url = f"https://api.ies.ed.gov/eric/?{params}"
            data = http_get_json(url, polite_mailto=spec.polite_mailto)
            resp_body = data.get("response", {})
            if pages == 0:
                total_reported = int(resp_body.get("numFound", 0))
            docs = resp_body.get("docs", [])
            if not docs:
                stop_reason = "exhausted_all_results"
                break
            fetched_unfiltered += len(docs)
            for doc in docs:
                yr = doc.get("publicationdateyear")
                yr_int = int(yr) if yr is not None and str(yr).isdigit() else None
                if yr_int is not None and not (spec.year_start <= yr_int <= spec.year_end):
                    continue
                raw_id = str(doc.get("id") or "").strip()
                au_raw = doc.get("author") or []
                if isinstance(au_raw, list):
                    au_str, au_trunc = _pack_authors([str(a) for a in au_raw])
                else:
                    decoded_single = clean_upstream_text(str(au_raw))
                    au_str, au_trunc = _pack_authors([p for p in decoded_single.split(";") if p.strip()])
                pt_raw = doc.get("publicationtype") or []
                pt_str = str(pt_raw[0]) if isinstance(pt_raw, list) and pt_raw else "article"
                rec_obj: Dict[str, object] = {
                    "source": "IES ERIC",
                    "id": raw_id,
                    "eric_id": raw_id,
                    "doi": "",
                    "title": clean_upstream_text(doc.get("title") or ""),
                    "year": yr_int,
                    "authors": au_str,
                    "record_type": "report" if raw_id.upper().startswith("ED") or "report" in pt_str.lower() else "article",
                }
                if au_trunc:
                    rec_obj["authors_truncated"] = au_trunc
                rec_obj["eric_id"] = extract_eric_id(rec_obj)
                records.append(rec_obj)
            start += len(docs)
            pages += 1
            if start >= total_reported or len(docs) < rows:
                stop_reason = "exhausted_all_results"
                break
            stop_reason = f"reached_max_pages_per_api({spec.max_pages_per_api})"
            time.sleep(0.15)
    except Exception as exc:
        _attach_partial_provider_records(exc, records)
        raise
    meta = {
        "database": "IES ERIC",
        "endpoint": "https://api.ies.ed.gov/eric/",
        "query_string": q,
        "filters": f"client_side_year_filter:publicationdateyear in [{spec.year_start}, {spec.year_end}]",
        "total_reported_unfiltered": total_reported,
        "total_reported": total_reported,
        "fetched_before_year_filter": fetched_unfiltered,
        "retrieved_raw": len(records),
        "pages_fetched": pages,
        "stop_reason": stop_reason,
    }
    return records, meta


def harvest_arxiv(spec: SearchSpec) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    q = build_arxiv_query(spec.concept_blocks)
    ns = {"atom": "http://www.w3.org/2005/Atom", "opensearch": "http://a9.com/-/spec/opensearch/1.1/"}
    records: List[Dict[str, object]] = []
    start = 0
    page_size = 100
    total_reported = 0
    fetched_unfiltered = 0
    pages = 0
    stop_reason = "not_started"
    try:
        while pages < spec.max_pages_per_api:
            params = urllib.parse.urlencode({
                "search_query": q,
                "start": start,
                "max_results": page_size,
            })
            url = f"https://export.arxiv.org/api/query?{params}"
            xml_bytes, _, _ = http_get_bytes_logged(url, polite_mailto=spec.polite_mailto)
            root = ET.fromstring(xml_bytes)
            if pages == 0:
                total_el = root.find("opensearch:totalResults", ns)
                total_reported = int(total_el.text) if total_el is not None and total_el.text else 0
            entries = root.findall("atom:entry", ns)
            pages += 1
            if not entries:
                stop_reason = "exhausted_all_results"
                break
            fetched_unfiltered += len(entries)
            for entry in entries:
                aid = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
                raw_ti = re.sub(r"\s+", " ", (entry.findtext("atom:title", default="", namespaces=ns) or "")).strip()
                title = clean_upstream_text(raw_ti)
                pub = (entry.findtext("atom:published", default="", namespaces=ns) or "")[:4]
                yr_int = int(pub) if pub.isdigit() else None
                if yr_int is not None and not (spec.year_start <= yr_int <= spec.year_end):
                    continue
                doi_el = entry.find("{http://arxiv.org/schemas/atom}doi")
                doi = normalize_doi(doi_el.text if doi_el is not None else "")
                au_raw = [
                    (a.findtext("atom:name", default="", namespaces=ns) or "")
                    for a in entry.findall("atom:author", ns)
                ]
                au_str, au_trunc = _pack_authors(au_raw)
                rec_obj: Dict[str, object] = {
                    "source": "arXiv",
                    "id": aid,
                    "eric_id": "",
                    "doi": doi,
                    "title": title,
                    "year": yr_int,
                    "authors": au_str,
                    "record_type": "preprint",
                }
                if au_trunc:
                    rec_obj["authors_truncated"] = au_trunc
                records.append(rec_obj)
            start += len(entries)
            if start >= total_reported or len(entries) < page_size:
                stop_reason = "exhausted_all_results"
                break
            stop_reason = f"reached_max_pages_per_api({spec.max_pages_per_api})"
            time.sleep(3.1)
    except Exception as exc:
        _attach_partial_provider_records(exc, records)
        raise
    meta = {
        "database": "arXiv Atom API",
        "endpoint": "https://export.arxiv.org/api/query",
        "query_string": q,
        "filters": f"client_side_year_filter:published_year in [{spec.year_start}, {spec.year_end}],max_results=100",
        "total_reported_unfiltered": total_reported,
        "total_reported": total_reported,
        "fetched_before_year_filter": fetched_unfiltered,
        "retrieved_raw": len(records),
        "pages_fetched": pages,
        "stop_reason": stop_reason,
    }
    return records, meta


_DISPATCH: Dict[str, Callable[[SearchSpec], Tuple[List[Dict[str, object]], Dict[str, object]]]] = {
    "openalex": harvest_openalex,
    "crossref": harvest_crossref,
    "europe_pmc": harvest_europe_pmc,
    "semantic_scholar": harvest_semantic_scholar_bulk,
    "eric": harvest_eric,
    "arxiv": harvest_arxiv,
}


def run_multi_api_harvest(spec: SearchSpec) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    all_records: List[Dict[str, object]] = []
    meta_list: List[Dict[str, object]] = []
    for db_key in spec.databases:
        key = db_key.strip().lower()
        if key not in _DISPATCH:
            raise ValueError(f"Unsupported database key '{db_key}'. Choose from {sorted(_DISPATCH)}.")
        recs, meta = _DISPATCH[key](spec)
        all_records.extend(recs)
        meta_list.append(meta)
    return all_records, meta_list
