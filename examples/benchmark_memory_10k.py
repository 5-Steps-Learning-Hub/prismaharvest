#!/usr/bin/env python3
"""Measure peak Python heap allocation and OS RSS on a 10,000-record predominantly unique corpus."""
from __future__ import annotations

import json
from pathlib import Path
import platform
import sys
import time
import tracemalloc
from typing import Optional

try:
    import resource
except ImportError:  # pragma: no cover - Windows standard library lacks Unix `resource`
    resource = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prismaharvest import deduplicate_records


def build_10k_predominantly_unique_corpus() -> list[dict[str, object]]:
    """Construct 10,000 records comprising 8,500 distinct works and 1,500 cross-source duplicates."""
    adjectives = ("Longitudinal", "Bayesian", "Multilevel", "Polychoric", "Nonparametric", "Regularized", "Hierarchical", "Cross-National", "Adaptive", "Categorical")
    nouns = ("Measurement", "Calibration", "Reliability", "Equivalence", "Estimation", "Classification", "Linkage", "Screening", "Synthesis", "Validation")
    domains = ("Adolescent", "Elementary", "Clinical", "Bilingual", "Postsecondary", "Pediatric", "Neurocognitive", "Occupational", "Classroom", "Community")
    outcomes = ("Executive Function", "Reading Fluency", "Anxiety Symptoms", "Numeracy Skills", "Burnout Ratings", "Sleep Quality", "Self-Regulation", "Civic Attitudes", "Working Memory", "Caregiver Stress")

    records: list[dict[str, object]] = []
    for i in range(8500):
        a = adjectives[i % 10]
        n = nouns[(i // 10) % 10]
        d = domains[(i // 100) % 10]
        o = outcomes[(i // 1000) % 10].strip()
        yr = 2015 + (i % 12)
        doi = f"10.5555/synth.mem10k.{yr}.{100000 + i}" if (i % 4 != 0) else ""
        eric = f"EJ{9800000 + i}" if (i % 4 == 0) else ""
        records.append({
            "source": "OpenAlex" if doi else "IES ERIC",
            "id": f"SYNTH_10K_{i}",
            "eric_id": eric,
            "doi": doi,
            "year": yr,
            "title": f"{a} {n} of {d} {o} Inventories in Cohort {i}",
        })
    # Append 1,500 cross-source duplicates (1,000 exact DOI duplicates + 500 DOI-less exact normalized title-year duplicates)
    for j in range(1000):
        src_rec = records[j * 4 + 1]  # guaranteed non-empty DOI
        records.append({
            "source": "Crossref",
            "id": src_rec["doi"],
            "eric_id": "",
            "doi": f"https://doi.org/{src_rec['doi']}",
            "year": src_rec["year"],
            "title": str(src_rec["title"]) + ".",
        })
    for k in range(500):
        src_rec = records[k * 4]  # DOI-less ERIC entry
        records.append({
            "source": "Europe PMC",
            "id": f"SYNTH_EPMC_DUP_{k}",
            "eric_id": "",
            "doi": "",
            "year": src_rec["year"],
            "title": str(src_rec["title"]).lower(),
        })
    return records


def _measure_peak_rss_mib() -> Optional[float]:
    if resource is None:
        return None
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports ru_maxrss in KiB; macOS reports bytes
    return round(ru_maxrss / (1024 * 1024), 2) if sys.platform == "darwin" else round(ru_maxrss / 1024, 2)


def main() -> int:
    corpus = build_10k_predominantly_unique_corpus()
    tracemalloc.start()
    t0 = time.perf_counter()
    kept, dup_log = deduplicate_records(corpus, fuzzy_threshold=0.92)
    elapsed_s = round(time.perf_counter() - t0, 3)
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_mib = _measure_peak_rss_mib()
    report = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "input_records": len(corpus),
        "retained_unique_records": len(kept),
        "duplicates_removed": len(dup_log),
        "elapsed_seconds": elapsed_s,
        "peak_tracemalloc_mib": round(peak_traced_bytes / (1024 * 1024), 2),
        "peak_process_rss_mib": rss_mib,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
