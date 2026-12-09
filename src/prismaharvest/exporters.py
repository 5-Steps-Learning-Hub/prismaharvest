"""CSV and RIS import/export utilities for reference manager interoperability."""
from __future__ import annotations

import csv
from pathlib import Path
import re
from typing import Dict, List, Sequence

from .dedup import clean_upstream_text, extract_eric_id, sanitize_author_tokens


_CSV_KEY_ALIASES: Dict[str, str] = {
    "source": "source",
    "database": "source",
    "db": "source",
    "id": "id",
    "record_id": "id",
    "uid": "id",
    "eid": "id",
    "scopus eid": "id",
    "ut": "id",
    "ut (unique wos id)": "id",
    "unique-id": "id",
    "pmid": "id",
    "pubmed id": "id",
    "eric_id": "eric_id",
    "accession_number": "accession_number",
    "accession number": "accession_number",
    "an": "accession_number",
    "doi": "doi",
    "digital object identifier": "doi",
    "year": "year",
    "publication year": "year",
    "publication_year": "year",
    "pub_year": "year",
    "py": "year",
    "title": "title",
    "document title": "title",
    "article title": "title",
    "item title": "title",
    "ti": "title",
    "authors": "authors",
    "author": "authors",
    "au": "authors",
    "authors_truncated": "authors_truncated",
    "abstract": "abstract",
    "ab": "abstract",
    "record_type": "record_type",
    "document type": "record_type",
}

_ID_PRIORITY_HEADERS = (
    "id",
    "record_id",
    "uid",
    "eid",
    "scopus eid",
    "ut",
    "ut (unique wos id)",
    "unique-id",
    "pmid",
    "pubmed id",
)

_RIS_TYPE_MAP: Dict[str, str] = {
    "article": "JOUR",
    "journal-article": "JOUR",
    "journal article": "JOUR",
    "research-article": "JOUR",
    "review": "JOUR",
    "review-article": "JOUR",
    "methods-article": "JOUR",
    "validation study": "JOUR",
    "comparative study": "JOUR",
    "research support, non-u.s. gov't": "JOUR",
    "editorial": "JOUR",
    "letter": "JOUR",
    "erratum": "JOUR",
    "jour": "JOUR",
    "report": "RPRT",
    "technical-report": "RPRT",
    "rprt": "RPRT",
    "preprint": "UNPB",
    "posted-content": "UNPB",
    "working-paper": "UNPB",
    "unpb": "UNPB",
    "book": "BOOK",
    "monograph": "BOOK",
    "edited-book": "BOOK",
    "reference-book": "BOOK",
    "book-chapter": "CHAP",
    "book-section": "CHAP",
    "chap": "CHAP",
    "proceedings-article": "CPAPER",
    "conference-paper": "CPAPER",
    "conference paper": "CPAPER",
    "cpaper": "CPAPER",
    "proceedings": "CONF",
    "conference-proceedings": "CONF",
    "conf": "CONF",
    "dissertation": "THES",
    "thesis": "THES",
    "thes": "THES",
    "dataset": "DATA",
    "data": "DATA",
    "reference-entry": "ENCYC",
    "encyc": "ENCYC",
    "software": "COMP",
    "comp": "COMP",
    "standard": "STAND",
    "stand": "STAND",
    "peer-review": "GEN",
    "supplementary-materials": "GEN",
    "other": "GEN",
    "gen": "GEN",
}

_KNOWN_RIS_CODES = frozenset(set(_RIS_TYPE_MAP.values()) | {
    "ABST", "ADVS", "AGGR", "ANCIENT", "ART", "BILL", "BLOG", "CASE", "CATALOG",
    "CHART", "CLSWK", "CPAPER", "CTLG", "DBASE", "DICT", "EBOOK", "ECHAP",
    "EDBOOK", "EJOUR", "ELEC", "EQUA", "FIGURE", "GOVDOC", "GRANT", "HEAR",
    "ICOMM", "INPR", "JFULL", "LEGAL", "MANSCPT", "MAP", "MGZN", "MPCT",
    "MULTI", "MUSIC", "NEWS", "PAMP", "PAT", "PCOMM", "SER", "SLIDE", "SOUND",
    "STAT", "VIDEO",
})

RIS_AUTHOR_TRUNCATION_NOTE = "Upstream author list truncated in source metadata"

_POSITIVE_AUTHOR_TRUNC_N1_RE = re.compile(
    r"^(?:upstream\s+)?author(?:\s+list|s)?\s+(?:is\s+|was\s+|are\s+|were\s+)?truncated"
    r"(?:\s+in\s+(?:upstream\s+)?source(?:\s+metadata)?)?(?:\s*\(et\s+al\.?\))?\.?$",
    re.I,
)


def _is_positive_author_truncation_note(note_text: str) -> bool:
    """Recognize prismaharvest's canonical RIS N1 author-truncation note and explicit positive equivalents."""
    norm = re.sub(r"\s+", " ", (note_text or "").strip())
    return bool(_POSITIVE_AUTHOR_TRUNC_N1_RE.fullmatch(norm))


def _format_csv_cell_minimal(val: object) -> str:
    """Format a single CSV cell using RFC 4180 minimal quoting across Python 3.9-3.13 (always quoting CR, LF, ',', '\"')."""
    s = "" if val is None else str(val)
    if "," in s or '"' in s or "\n" in s or "\r" in s:
        return '"' + s.replace('"', '""') + '"'
    return s


def write_csv_dicts_utf8_lf(
    path: str | Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]
) -> None:
    """Write UTF-8/LF CSV rows while safely quoting embedded CR ('\\r') on all Python versions including 3.9."""
    out_lines = [",".join(_format_csv_cell_minimal(col) for col in fieldnames)]
    for row in rows:
        out_lines.append(",".join(_format_csv_cell_minimal(row.get(col, "")) for col in fieldnames))
    write_utf8_lf(path, "\n".join(out_lines) + "\n")


def write_utf8_lf(path: str | Path, content: str) -> None:
    """Write UTF-8 text with deterministic LF ('\\n') line endings across Linux, macOS, and Windows."""
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)


def _resolve_ris_ty(rec: Dict[str, object]) -> str:
    raw_rt = str(rec.get("record_type") or "").strip()
    if raw_rt:
        mapped = _RIS_TYPE_MAP.get(raw_rt.lower())
        if mapped:
            return mapped
        if raw_rt.upper() in _KNOWN_RIS_CODES:
            return raw_rt.upper()
    saved_ty = str(rec.get("ris_ty") or "").strip().upper()
    if saved_ty and re.fullmatch(r"[A-Z0-9]{2,8}", saved_ty):
        return saved_ty
    return "GEN" if raw_rt else "JOUR"


def _is_truthy_flag(val: object) -> bool:
    return str(val or "").strip().lower() in ("true", "1", "yes")


def export_csv(records: List[Dict[str, object]], path: str | Path) -> None:
    base_fields = ["source", "id", "eric_id", "doi", "year", "title"]
    optional_fields = [
        col for col in (
            "accession_number",
            "snowball_direction",
            "authors",
            "authors_truncated",
            "record_type",
            "abstract",
            "ambiguous_candidates_skipped",
        )
        if any(str(r.get(col) or "").strip() for r in records)
    ]
    fields = base_fields + optional_fields
    prepared: List[Dict[str, object]] = []
    for r in records:
        row_out = {k: r.get(k, "") for k in fields}
        if not row_out.get("eric_id"):
            row_out["eric_id"] = extract_eric_id(r)
        prepared.append(row_out)
    write_csv_dicts_utf8_lf(path, fields, prepared)


def export_ris(records: List[Dict[str, object]], path: str | Path) -> None:
    lines: List[str] = []
    for r in records:
        ris_ty = _resolve_ris_ty(r)
        lines.append(f"TY  - {ris_ty}")
        rec_id = str(r.get("id") or "").strip()
        eric_code = extract_eric_id(r)
        ext_an = str(r.get("accession_number") or "").strip()
        if rec_id:
            lines.append(f"ID  - {rec_id}")
        an_primary = ext_an or eric_code
        if an_primary:
            lines.append(f"AN  - {an_primary}")
        if eric_code and ext_an and eric_code.upper() not in {rec_id.upper(), ext_an.upper()}:
            lines.append(f"AN  - {eric_code}")
        authors_val = str(r.get("authors") or "").strip()
        truncated_au = _is_truthy_flag(r.get("authors_truncated"))
        if authors_val:
            unescaped_authors = (
                clean_upstream_text(authors_val)
                if ("&#" in authors_val or "&amp;" in authors_val)
                else authors_val
            )
            clean_aus, saw_etal = sanitize_author_tokens(unescaped_authors.split(";"))
            truncated_au = truncated_au or saw_etal
            for au in clean_aus:
                lines.append(f"AU  - {au}")
        if truncated_au:
            lines.append(f"N1  - {RIS_AUTHOR_TRUNCATION_NOTE}")
        if r.get("title"):
            clean_ti = re.sub(r"[\r\n]+", " ", str(r["title"])).strip()
            if clean_ti:
                lines.append(f"TI  - {clean_ti}")
        if r.get("year") is not None and str(r.get("year")).strip() != "":
            lines.append(f"PY  - {r['year']}")
        if r.get("doi"):
            lines.append(f"DO  - {r['doi']}")
        if r.get("abstract"):
            clean_ab = re.sub(r"\s+", " ", str(r["abstract"])).strip()
            if clean_ab:
                lines.append(f"AB  - {clean_ab}")
        if r.get("source"):
            lines.append(f"DB  - {r['source']}")
        lines.append("ER  - ")
        lines.append("")
    write_utf8_lf(path, "\n".join(lines))


def read_ris_or_csv(path: str | Path) -> List[Dict[str, object]]:
    p = Path(path)
    if p.suffix.lower() == ".ris":
        records: List[Dict[str, object]] = []
        cur: Dict[str, object] = {}
        authors_buf: List[str] = []
        active_field = ""
        for raw_line in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            clean_line = raw_line.lstrip("\ufeff")
            m = re.match(r"^([A-Z0-9]{2})\s{1,2}-\s?(.*)$", clean_line)
            if not m:
                cont = clean_line.strip()
                if cur and cont and active_field:
                    if active_field == "abstract" and cur.get("abstract"):
                        cur["abstract"] = f"{cur['abstract']} {cont}"
                    elif active_field == "title" and cur.get("title"):
                        cur["title"] = f"{cur['title']} {cont}"
                    elif active_field == "author" and authors_buf:
                        authors_buf[-1] = f"{authors_buf[-1]} {cont}"
                continue
            tag, val = m.group(1), m.group(2).strip()
            active_field = ""
            if tag == "TY":
                cur = {
                    "source": "RIS_Import",
                    "id": "",
                    "eric_id": "",
                    "accession_number": "",
                    "doi": "",
                    "title": "",
                    "year": "",
                    "record_type": val,
                    "ris_ty": val,
                }
                authors_buf = []
            elif tag == "ID":
                cur["id"] = val
            elif tag == "AN":
                parsed_eric = extract_eric_id({"eric_id": val})
                if parsed_eric:
                    if not cur.get("eric_id"):
                        cur["eric_id"] = parsed_eric
                    if not cur.get("accession_number"):
                        cur["accession_number"] = val
                else:
                    cur["accession_number"] = val
                if not cur.get("id"):
                    cur["id"] = val
            elif tag in ("AU", "A1"):
                if val:
                    authors_buf.append(val)
                    active_field = "author"
            elif tag == "N1":
                if _is_positive_author_truncation_note(val):
                    cur["authors_truncated"] = "True"
            elif tag in ("TI", "T1", "CT", "BT"):
                if not cur.get("title") or tag in ("TI", "T1"):
                    cur["title"] = val
                    active_field = "title"
            elif tag in ("PY", "Y1", "DA"):
                if not cur.get("year"):
                    ym = re.search(r"\b(19|20)\d{2}\b", val)
                    cur["year"] = int(ym.group(0)) if ym else ""
            elif tag in ("DO", "DI"):
                if not cur.get("doi"):
                    cur["doi"] = val
            elif tag in ("AB", "N2"):
                if not cur.get("abstract"):
                    cur["abstract"] = val
                active_field = "abstract"
            elif tag in ("DB", "DP"):
                if tag == "DB" or cur.get("source") == "RIS_Import":
                    cur["source"] = val
            elif tag == "ER":
                if cur:
                    if authors_buf:
                        clean_aus, saw_etal = sanitize_author_tokens(authors_buf)
                        cur["authors"] = "; ".join(clean_aus)
                        if saw_etal:
                            cur["authors_truncated"] = "True"
                    if not cur.get("eric_id"):
                        cur["eric_id"] = extract_eric_id(cur)
                    records.append(cur)
                    cur = {}
                    authors_buf = []
                    active_field = ""
        return records

    with p.open("r", encoding="utf-8-sig", newline="", errors="replace") as fh:
        raw_rows = list(csv.DictReader(fh))
    normalized_rows: List[Dict[str, object]] = []
    for row in raw_rows:
        out: Dict[str, object] = dict(row)
        lowered_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
        for k, v in row.items():
            if k is None:
                continue
            canon = _CSV_KEY_ALIASES.get(k.strip().lower())
            if canon and canon != "id" and not out.get(canon):
                out[canon] = v
        if not str(out.get("id") or "").strip():
            for id_alias in _ID_PRIORITY_HEADERS:
                cand_id = str(lowered_map.get(id_alias) or "").strip()
                if cand_id:
                    out["id"] = cand_id
                    break
        out["eric_id"] = extract_eric_id(out)
        normalized_rows.append(out)
    return normalized_rows
