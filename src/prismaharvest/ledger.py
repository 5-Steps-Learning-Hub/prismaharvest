"""Cryptographic SHA-256 and PRISMA 2020 flow-conservation audit verifier."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
from typing import Dict, List, Set

VALID_PRISMA_STAGES = frozenset({
    "DUPLICATE_INDEX_RECORD",
    "SCREENED_OUT_TITLE_ABSTRACT",
    "SOUGHT_NOT_RETRIEVED",
    "ASSESSED_FULLTEXT_EXCLUDED",
    "INCLUDED_PRIMARY_STUDY",
    "CATALOGED_CONTEXTUAL_METHODOLOGICAL",
})


def compute_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def reconcile_prisma_ledger(
    raw_total: int,
    duplicates_removed: int,
    screened_records: List[Dict[str, object]],
    stage_column: str = "prisma_stage",
    study_id_column: str = "study_id",
    require_study_id: bool = True,
) -> Dict[str, object]:
    """Verify exact PRISMA 2020 flow arithmetic across identification, screening, and inclusion.

    By default (`require_study_id=True`), every `INCLUDED_PRIMARY_STUDY` report row must supply a
    non-empty `study_id` string so study-level synthesis counts reflect explicit report-to-study linkage
    rather than unlinked report counts. When `require_study_id=False` is explicitly opted into, missing
    `study_id` values are counted via disjoint integer arithmetic (`unlinked_included_reports`) without
    synthesizing placeholder ID strings that could collide with literal user IDs.
    """
    if (
        isinstance(raw_total, bool)
        or not isinstance(raw_total, int)
        or isinstance(duplicates_removed, bool)
        or not isinstance(duplicates_removed, int)
        or raw_total < 0
        or duplicates_removed < 0
    ):
        raise ValueError("raw_total and duplicates_removed must be non-negative integers.")

    unique_count = len(screened_records)
    if raw_total - duplicates_removed != unique_count:
        raise ValueError(
            f"PRISMA identification conservation failed: raw ({raw_total}) - "
            f"duplicates ({duplicates_removed}) != unique ({unique_count})."
        )

    counts: Counter[str] = Counter()
    explicit_study_ids: Set[str] = set()
    unlinked_included_reports = 0
    for idx, row in enumerate(screened_records):
        raw_val = row.get(stage_column)
        st = str(raw_val).strip() if raw_val is not None else ""
        if not st:
            raise ValueError(f"Row {idx} is missing required '{stage_column}' value.")
        if st not in VALID_PRISMA_STAGES:
            raise ValueError(f"Row {idx} carries invalid PRISMA stage '{st}'.")
        counts[st] += 1
        if st == "INCLUDED_PRIMARY_STUDY":
            raw_sid = row.get(study_id_column)
            sid = str(raw_sid).strip() if raw_sid is not None else ""
            if not sid:
                if require_study_id:
                    raise ValueError(
                        f"Row {idx} with stage 'INCLUDED_PRIMARY_STUDY' is missing required "
                        f"non-empty '{study_id_column}' value (pass require_study_id=False to "
                        f"count unlinked reports individually)."
                    )
                unlinked_included_reports += 1
            else:
                explicit_study_ids.add(sid)

    post_dedup_screened = unique_count - counts["DUPLICATE_INDEX_RECORD"]
    sought_for_retrieval = (
        counts["SOUGHT_NOT_RETRIEVED"]
        + counts["ASSESSED_FULLTEXT_EXCLUDED"]
        + counts["INCLUDED_PRIMARY_STUDY"]
    )
    assessed_for_eligibility = (
        counts["ASSESSED_FULLTEXT_EXCLUDED"] + counts["INCLUDED_PRIMARY_STUDY"]
    )

    if (
        counts["SCREENED_OUT_TITLE_ABSTRACT"]
        + counts["CATALOGED_CONTEXTUAL_METHODOLOGICAL"]
        + sought_for_retrieval
        != post_dedup_screened
    ):
        raise ValueError("PRISMA screening partition failed to sum to post-dedup screened total.")

    return {
        "records_identified_raw": raw_total,
        "duplicates_removed_automated": duplicates_removed,
        "unique_records_loaded": unique_count,
        "additional_index_duplicates": counts["DUPLICATE_INDEX_RECORD"],
        "records_screened_title_abstract": post_dedup_screened,
        "records_excluded_title_abstract": counts["SCREENED_OUT_TITLE_ABSTRACT"],
        "contextual_or_methodological_cataloged": counts["CATALOGED_CONTEXTUAL_METHODOLOGICAL"],
        "reports_sought_for_retrieval": sought_for_retrieval,
        "reports_not_retrieved": counts["SOUGHT_NOT_RETRIEVED"],
        "reports_assessed_for_eligibility": assessed_for_eligibility,
        "reports_excluded_fulltext": counts["ASSESSED_FULLTEXT_EXCLUDED"],
        "reports_of_included_studies": counts["INCLUDED_PRIMARY_STUDY"],
        "studies_included_in_synthesis": len(explicit_study_ids) + unlinked_included_reports,
        "unlinked_included_reports": unlinked_included_reports,
        "arithmetic_conservation_verified": True,
    }
