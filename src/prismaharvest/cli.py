"""Command-line interface for prismaharvest."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import time
from typing import Dict, List
import uuid

from . import __version__
from .dedup import deduplicate_records
from .exporters import export_csv, export_ris, read_ris_or_csv, write_csv_dicts_utf8_lf, write_utf8_lf
from . import harvesters
from .ledger import compute_sha256
from .query import SearchSpec, build_canonical_boolean
from .snowball import harvest_seed_snowball

_MANAGED_HARVEST_ARTIFACTS = (
    "raw_records.csv",
    "deduped_records.csv",
    "deduped_records.ris",
    "duplicates_audit_log.json",
    "seed_snowball_audit.csv",
    "prisma_s_summary.json",
    "harvest_incomplete_status.json",
    "partial_raw_records.csv",
)


def _purge_stale_harvest_outputs(out_dir: Path) -> None:
    """Remove prior complete or incomplete harvest files before starting a fresh run in out_dir."""
    for fname in _MANAGED_HARVEST_ARTIFACTS:
        target = out_dir / fname
        if target.is_file():
            target.unlink()


def _write_seed_audit_csv(seed_rows: List[Dict[str, object]], path: Path) -> None:
    if not seed_rows:
        return
    write_csv_dicts_utf8_lf(path, list(seed_rows[0].keys()), seed_rows)


def cmd_harvest(args: argparse.Namespace) -> int:
    spec = SearchSpec.from_json(args.spec)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _purge_stale_harvest_outputs(out_dir)

    now_utc = dt.datetime.now(dt.timezone.utc)
    ts = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()

    api_raw: List[Dict[str, object]] = []
    api_meta: List[Dict[str, object]] = []
    snow_raw: List[Dict[str, object]] = []
    seed_audit: List[Dict[str, object]] = []
    current_stage = "initialization"

    try:
        for db_key in spec.databases:
            key = db_key.strip().lower()
            if key not in harvesters._DISPATCH:
                raise ValueError(
                    f"Unsupported database key '{db_key}'. Choose from {sorted(harvesters._DISPATCH)}."
                )
            current_stage = f"database:{key}"
            recs, meta = harvesters._DISPATCH[key](spec)
            api_raw.extend(recs)
            api_meta.append(meta)

        if spec.seed_dois:
            current_stage = "seed_snowball"
            snow_raw, snow_meta, seed_audit = harvest_seed_snowball(spec)
            api_meta.append(snow_meta)
    except Exception as exc:
        failed_stage = str(getattr(exc, "prismaharvest_failed_stage", "") or current_stage)
        extra_partial = list(getattr(exc, "prismaharvest_partial_records", []) or [])
        partial_seed_audit = list(getattr(exc, "prismaharvest_seed_audit", []) or seed_audit)
        partial_raw = api_raw + (snow_raw if snow_raw else extra_partial)

        if partial_seed_audit:
            _write_seed_audit_csv(partial_seed_audit, out_dir / "seed_snowball_audit.csv")

        err_report: Dict[str, object] = {
            "prismaharvest_version": __version__,
            "run_id": run_id,
            "execution_timestamp_utc": ts,
            "status": "incomplete_error",
            "failed_stage": failed_stage,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "completed_sources": api_meta,
            "partial_raw_records_count": len(partial_raw),
        }
        if partial_raw:
            partial_csv = out_dir / "partial_raw_records.csv"
            export_csv(partial_raw, partial_csv)
            err_report["sha256_partial_raw_csv"] = compute_sha256(partial_csv)
        write_utf8_lf(
            out_dir / "harvest_incomplete_status.json",
            json.dumps(err_report, indent=2, ensure_ascii=False) + "\n",
        )
        raise

    api_dedup, _ = deduplicate_records(api_raw, fuzzy_threshold=spec.fuzzy_threshold)
    combined_raw = api_raw + snow_raw
    deduped, dup_log = deduplicate_records(combined_raw, fuzzy_threshold=spec.fuzzy_threshold)
    harvest_and_dedup_s = round(time.perf_counter() - t0, 2)

    raw_csv_path = out_dir / "raw_records.csv"
    csv_path = out_dir / "deduped_records.csv"
    ris_path = out_dir / "deduped_records.ris"
    dup_path = out_dir / "duplicates_audit_log.json"
    export_csv(combined_raw, raw_csv_path)
    export_csv(deduped, csv_path)
    export_ris(deduped, ris_path)
    write_utf8_lf(dup_path, json.dumps(dup_log, indent=2, ensure_ascii=False) + "\n")

    if seed_audit:
        _write_seed_audit_csv(seed_audit, out_dir / "seed_snowball_audit.csv")

    sha_raw = compute_sha256(raw_csv_path)
    sha_csv = compute_sha256(csv_path)
    sha_ris = compute_sha256(ris_path)
    total_elapsed_s = round(time.perf_counter() - t0, 2)

    cross_source_dups = sum(1 for d in dup_log if d.get("cross_source"))
    within_source_dups = len(dup_log) - cross_source_dups

    summary = {
        "prismaharvest_version": __version__,
        "run_id": run_id,
        "status": "completed",
        "execution_timestamp_utc": ts,
        "harvest_and_dedup_seconds": harvest_and_dedup_s,
        "elapsed_seconds": total_elapsed_s,
        "review_title": spec.review_title,
        "canonical_boolean_query": build_canonical_boolean(spec.concept_blocks),
        "fuzzy_threshold": spec.fuzzy_threshold,
        "max_pages_per_api": spec.max_pages_per_api,
        "max_forward_snowball_pages": spec.max_forward_snowball_pages,
        "per_source_breakdown": api_meta,
        "multi_api_raw_total": len(api_raw),
        "multi_api_unique_deduped": len(api_dedup),
        "snowball_raw_total": len(snow_raw),
        "combined_raw_records": len(combined_raw),
        "duplicates_removed": len(dup_log),
        "duplicates_removed_within_source": within_source_dups,
        "duplicates_removed_cross_source": cross_source_dups,
        "unique_records_exported": len(deduped),
        "sha256_raw_csv": sha_raw,
        "sha256_deduped_csv": sha_csv,
        "sha256_deduped_ris": sha_ris,
    }
    write_utf8_lf(
        out_dir / "prisma_s_summary.json",
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "per_source_breakdown"}, indent=2))
    return 0


def cmd_dedup(args: argparse.Namespace) -> int:
    records: List[dict] = []
    for inp in args.inputs:
        records.extend(read_ris_or_csv(inp))
    deduped, dup_log = deduplicate_records(records, fuzzy_threshold=args.threshold)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix.lower() == ".ris":
        export_ris(deduped, out_p)
    else:
        export_csv(deduped, out_p)
    if args.audit_log:
        write_utf8_lf(args.audit_log, json.dumps(dup_log, indent=2, ensure_ascii=False) + "\n")
    print(f"Input={len(records)} -> Unique={len(deduped)} (Removed={len(dup_log)})")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prismaharvest", description="PRISMA 2020 & PRISMA-S multi-API toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_harv = sub.add_parser("harvest", help="Execute multi-API + citation snowball harvest from JSON spec")
    p_harv.add_argument("--spec", required=True, help="Path to SearchSpec JSON")
    p_harv.add_argument("--out-dir", required=True, help="Output directory for CSV/RIS/JSON files")
    p_harv.set_defaults(func=cmd_harvest)

    p_ded = sub.add_parser("dedup", help="Deduplicate local CSV/RIS files with rule guards")
    p_ded.add_argument("inputs", nargs="+", help="Input CSV or RIS files")
    p_ded.add_argument("--output", required=True, help="Output CSV or RIS file")
    p_ded.add_argument("--threshold", type=float, default=0.92, help="Fuzzy title similarity threshold")
    p_ded.add_argument("--audit-log", default="", help="Optional output path for JSON duplicate removal log")
    p_ded.set_defaults(func=cmd_dedup)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
