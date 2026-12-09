#!/usr/bin/env python3
"""Reproduce all five Use Case 2 benchmark configurations, pairwise link checks, and permutation tests."""
from __future__ import annotations

from collections import Counter
import csv
from difflib import SequenceMatcher
from itertools import combinations
import json
from pathlib import Path
import random
import sys
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from prismaharvest import deduplicate_records, naive_fuzzy_deduplicate, normalize_doi, normalize_title


def exact_doi_or_title_deduplicate(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Strict exact normalized DOI or identical normalized title deduplicator."""
    kept, _ = exact_doi_or_title_with_decisions(records)
    return kept


def exact_doi_or_title_with_decisions(
    records: List[Dict[str, object]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Exact DOI or identical normalized title baseline returning merge decisions for pairwise evaluation."""
    retained: List[Dict[str, object]] = []
    decisions: List[Dict[str, object]] = []
    doi_owner: Dict[str, int] = {}
    title_owner: Dict[str, int] = {}
    for idx, rec in enumerate(records):
        doi = normalize_doi(str(rec.get("doi") or ""))
        norm_t = normalize_title(str(rec.get("title") or ""))
        if doi and doi in doi_owner:
            decisions.append({"input_index": idx, "matched_retained_index": doi_owner[doi], "reason": "EXACT_DOI"})
            continue
        if norm_t and norm_t in title_owner:
            decisions.append({"input_index": idx, "matched_retained_index": title_owner[norm_t], "reason": "EXACT_TITLE"})
            continue
        ret_i = len(retained)
        if doi:
            doi_owner[doi] = ret_i
        if norm_t:
            title_owner[norm_t] = ret_i
        retained.append(dict(rec))
    return retained, decisions


def naive_fuzzy_with_decisions(
    records: List[Dict[str, object]],
    fuzzy_threshold: float = 0.90,
    max_year_gap: int = 1,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Instrument `naive_fuzzy_deduplicate` with merge target indices for pairwise link verification."""
    retained: List[Dict[str, object]] = []
    decisions: List[Dict[str, object]] = []
    doi_owner: Dict[str, int] = {}
    seen_titles: List[Tuple[str, Optional[int], int]] = []
    for idx, rec in enumerate(records):
        doi = normalize_doi(str(rec.get("doi") or ""))
        if doi and doi in doi_owner:
            decisions.append({"input_index": idx, "matched_retained_index": doi_owner[doi], "reason": "EXACT_DOI"})
            continue
        norm_t = normalize_title(str(rec.get("title") or ""))
        raw_y = rec.get("year")
        year = int(str(raw_y)) if raw_y is not None and str(raw_y).strip().isdigit() else None
        matched_i: Optional[int] = None
        if norm_t:
            for prev_t, prev_y, ret_i in seen_titles:
                if year is not None and prev_y is not None and abs(year - prev_y) > max_year_gap:
                    continue
                if norm_t == prev_t or SequenceMatcher(None, norm_t, prev_t).ratio() >= fuzzy_threshold:
                    matched_i = ret_i
                    break
        if matched_i is not None:
            decisions.append({"input_index": idx, "matched_retained_index": matched_i, "reason": "NAIVE_FUZZY"})
            continue
        ret_i = len(retained)
        if doi:
            doi_owner[doi] = ret_i
        if norm_t:
            seen_titles.append((norm_t, year, ret_i))
        retained.append(dict(rec))
    return retained, decisions


def evaluate_pairwise_clusters(
    rows: List[Dict[str, object]],
    kept: List[Dict[str, object]],
    decisions: List[Dict[str, object]],
) -> Dict[str, object]:
    """Verify every pairwise merge link directly against ground-truth true_work_id cluster labels."""
    groups = [[str(r["true_work_id"])] for r in kept]
    for dec in decisions:
        groups[int(dec["matched_retained_index"])].append(str(rows[int(dec["input_index"])]["true_work_id"]))
    true_pairs = sum(n * (n - 1) // 2 for n in Counter(str(r["true_work_id"]) for r in rows).values())
    tp = fp = 0
    for grp in groups:
        for a, b in combinations(grp, 2):
            if a == b:
                tp += 1
            else:
                fp += 1
    fn = true_pairs - tp
    prec = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
    rec = round(tp / true_pairs, 4) if true_pairs else 1.0
    f1 = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0
    return {
        "ground_truth_intra_work_pairs": true_pairs,
        "pairwise_tp": tp,
        "pairwise_fp": fp,
        "pairwise_fn": fn,
        "pairwise_precision": prec,
        "pairwise_recall": rec,
        "pairwise_f1": f1,
    }


def evaluate_method(
    kept: List[Dict[str, object]],
    total_records: Optional[int] = None,
    true_unique: Optional[int] = None,
    adversarial_pairs: Optional[int] = None,
) -> Dict[str, object]:
    """Compute record-level deduplication accuracy metrics from dynamic corpus denominators."""
    if total_records is None or true_unique is None or adversarial_pairs is None:
        here = Path(__file__).resolve().parent
        with (here / "adversarial_corpus_240.csv").open(encoding="utf-8-sig") as fh:
            all_rows = list(csv.DictReader(fh))
        total_records = len(all_rows)
        true_unique = len({str(r["true_work_id"]) for r in all_rows})
        adversarial_pairs = sum(1 for r in all_rows if str(r["pair_type"]).startswith("adversarial_")) // 2

    unique_preserved = len({str(r["true_work_id"]) for r in kept})
    false_merges = true_unique - unique_preserved
    total_removed = total_records - len(kept)
    true_dups_removed = total_removed - false_merges
    true_dups_total = total_records - true_unique
    missed_dups = true_dups_total - true_dups_removed
    precision = round(true_dups_removed / total_removed, 4) if total_removed else 1.0
    recall = round(true_dups_removed / true_dups_total, 4) if true_dups_total else 1.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0
    return {
        "retained_count": len(kept),
        "true_unique_works": true_unique,
        "unique_works_preserved": unique_preserved,
        "falsely_merged_distinct_works": false_merges,
        "adversarial_pair_collision_rate_pct": round(100.0 * false_merges / adversarial_pairs, 2) if adversarial_pairs else 0.0,
        "true_duplicates_removed": true_dups_removed,
        "missed_duplicates": missed_dups,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    with (here / "adversarial_corpus_240.csv").open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    total_records = len(rows)
    records_with_doi = sum(1 for r in rows if str(r.get("doi") or "").strip())
    true_unique = len({str(r["true_work_id"]) for r in rows})
    adv_rows = [r for r in rows if str(r["pair_type"]).startswith("adversarial_")]
    adv_pairs = list(zip(adv_rows[::2], adv_rows[1::2]))

    raw_ratios = [SequenceMatcher(None, a["title"], b["title"]).ratio() for a, b in adv_pairs]
    norm_ratios = [SequenceMatcher(None, normalize_title(a["title"]), normalize_title(b["title"])).ratio() for a, b in adv_pairs]

    runners: List[Tuple[str, Callable[[List[Dict[str, object]]], Tuple[List[Dict[str, object]], List[Dict[str, object]]]]]] = [
        ("prismaharvest_safeguarded_0.92", lambda data: deduplicate_records(data, fuzzy_threshold=0.92)),
        ("prismaharvest_safeguarded_0.88", lambda data: deduplicate_records(data, fuzzy_threshold=0.88)),
        ("exact_doi_or_identical_title_only", exact_doi_or_title_with_decisions),
        ("naive_fuzzy_0.92", lambda data: naive_fuzzy_with_decisions(data, fuzzy_threshold=0.92)),
        ("naive_fuzzy_0.90", lambda data: naive_fuzzy_with_decisions(data, fuzzy_threshold=0.90)),
    ]

    assert len(naive_fuzzy_deduplicate(rows, 0.92)) == len(naive_fuzzy_with_decisions(rows, 0.92)[0])
    assert len(naive_fuzzy_deduplicate(rows, 0.90)) == len(naive_fuzzy_with_decisions(rows, 0.90)[0])

    methods_out: Dict[str, Dict[str, object]] = {}
    perm_checks: Dict[str, Dict[str, object]] = {}

    for name, runner in runners:
        orig_kept, orig_dec = runner(rows)
        methods_out[name] = evaluate_method(orig_kept, total_records, true_unique, len(adv_pairs))
        pw = evaluate_pairwise_clusters(rows, orig_kept, orig_dec)
        rev_rows = rows[::-1]
        pw_rev = evaluate_pairwise_clusters(rev_rows, *runner(rev_rows))
        perm_pass = 0
        for seed in range(20):
            shuf = rows.copy()
            random.Random(seed).shuffle(shuf)
            if evaluate_pairwise_clusters(shuf, *runner(shuf)) == pw:
                perm_pass += 1
        perm_checks[name] = {
            **pw,
            "reverse_order_identical": pw_rev == pw,
            "random_permutations_identical_out_of_20": perm_pass,
        }

    results = {
        "corpus_provenance": (
            "Constructed synthetic benchmark corpus of 240 records (130 assigned synthetic test DOIs "
            "under Crossref's 10.5555 test prefix [10.5555/synth.uc2.*] and 110 without DOIs, with "
            "synthetic record IDs SYNTH_OA_*, SYNTH_EPMC_*, and SYNTH_LOCAL_* in the id column and "
            "format-conforming local synthetic ERIC strings ED990101-ED990205 and EJ9990001-EJ9991020)."
        ),
        "corpus_total_records": total_records,
        "records_with_doi": records_with_doi,
        "ground_truth_unique_works": true_unique,
        "ground_truth_true_duplicates": total_records - true_unique,
        "adversarial_high_similarity_pairs": len(adv_pairs),
        "adversarial_similarity_range_raw": [round(min(raw_ratios), 4), round(max(raw_ratios), 4)],
        "adversarial_similarity_range_normalized": [round(min(norm_ratios), 4), round(max(norm_ratios), 4)],
        "methods": methods_out,
        "pairwise_and_permutation_verification": perm_checks,
    }

    out_json = here / "uc2_benchmark_results.json"
    with out_json.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(results, indent=2) + "\n")

    print(
        f"Adversarial pair SequenceMatcher range: raw={results['adversarial_similarity_range_raw']} | "
        f"normalized={results['adversarial_similarity_range_normalized']}"
    )
    for name, metrics in results["methods"].items():
        pw = results["pairwise_and_permutation_verification"][name]
        print(
            f"{name:34s} | retained={metrics['retained_count']:3d} | "
            f"preserved={metrics['unique_works_preserved']:3d}/{true_unique} | "
            f"false_merges={metrics['falsely_merged_distinct_works']:2d}/{len(adv_pairs)} "
            f"| pairwise TP={pw['pairwise_tp']:3d} FP={pw['pairwise_fp']:2d} FN={pw['pairwise_fn']:3d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
