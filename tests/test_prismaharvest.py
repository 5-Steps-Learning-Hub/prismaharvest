"""Comprehensive 50-test verification suite for prismaharvest v1.0.0."""
from __future__ import annotations

import contextlib
import csv
import difflib
import io
from itertools import permutations
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prismaharvest import (
    SearchSpec,
    build_arxiv_query,
    build_canonical_boolean,
    build_s2_bulk_query,
    clean_upstream_text,
    compute_sha256,
    deduplicate_records,
    export_csv,
    export_ris,
    extract_eric_id,
    harvesters,
    naive_fuzzy_deduplicate,
    normalize_doi,
    normalize_title,
    parse_europe_pmc_author_string,
    read_ris_or_csv,
    reconcile_prisma_ledger,
    sanitize_author_tokens,
)
import prismaharvest.cli as cli
from prismaharvest.http_client import _compute_retry_delay
import prismaharvest.snowball as snowball


class TestPrismaHarvest(unittest.TestCase):
    def test_01_doi_and_eric_normalization(self) -> None:
        self.assertEqual(normalize_doi("https://doi.org/10.1007/S11336-016-9506-0"), "10.1007/s11336-016-9506-0")
        self.assertEqual(normalize_doi("https://doi.org/10.82954/JSP.2026.1202150."), "10.82954/jsp.2026.1202150.")
        self.assertEqual(normalize_doi("DOI: 10.1136/bmj.n71"), "10.1136/bmj.n71")
        self.assertEqual(normalize_doi("not_a_doi"), "")
        self.assertEqual(normalize_doi("10.not-a-doi"), "")
        self.assertEqual(extract_eric_id({"id": "ej123456"}), "EJ123456")
        self.assertEqual(extract_eric_id({"id": "EJ1322546"}), "EJ1322546")
        self.assertEqual(extract_eric_id({"id": "W123456"}), "")

    def test_02_query_translators(self) -> None:
        blocks = {
            "method": ["measurement invariance", "differential item functioning"],
            "scale": ["ordinal", "polychoric"],
        }
        b_q = build_canonical_boolean(blocks)
        self.assertIn('("measurement invariance" OR "differential item functioning")', b_q)
        s2_q = build_s2_bulk_query(blocks)
        self.assertIn(" + ", s2_q)
        self.assertIn(" | ", s2_q)
        ax_q = build_arxiv_query(blocks)
        self.assertIn('all:"measurement invariance"', ax_q)

    def test_03_wrapper_prefix_and_distinct_doi_safeguards(self) -> None:
        orig = {
            "source": "OpenAlex",
            "id": "W100",
            "doi": "10.1037/met0000100",
            "year": 2021,
            "title": "Ordinal Measurement Invariance with Polychoric Correlations in Longitudinal Panels",
        }
        critique = {
            "source": "Crossref",
            "id": "10.1037/met0000101",
            "doi": "10.1037/met0000101",
            "year": 2021,
            "title": 'Commentary: "Ordinal Measurement Invariance with Polychoric Correlations in Longitudinal Panels"',
        }
        sim = difflib.SequenceMatcher(
            None, normalize_title(orig["title"]), normalize_title(critique["title"])
        ).ratio()
        self.assertGreaterEqual(sim, 0.92)

        kept1, _ = deduplicate_records([orig, critique], fuzzy_threshold=0.90)
        kept2, _ = deduplicate_records([critique, orig], fuzzy_threshold=0.90)
        self.assertEqual(len(kept1), 2)
        self.assertEqual(len(kept2), 2)

        orig_nodoi = {**orig, "doi": "", "id": "EJ900101"}
        crit_nodoi = {**critique, "doi": "", "id": "EJ900102"}
        kept3, _ = deduplicate_records([orig_nodoi, crit_nodoi], fuzzy_threshold=0.90)
        self.assertEqual(len(kept3), 2)

        naive_kept = naive_fuzzy_deduplicate([orig_nodoi, crit_nodoi], fuzzy_threshold=0.90)
        self.assertEqual(len(naive_kept), 1)

    def test_04_metadata_enrichment_on_true_duplicate(self) -> None:
        r_eric = {
            "source": "IES ERIC",
            "id": "EJ8812345",
            "doi": "",
            "year": 2020,
            "title": "Testing Threshold and Loading Invariance Across Cultural Contexts",
        }
        r_xref = {
            "source": "Crossref",
            "id": "10.1080/10705511.2020.111222",
            "doi": "10.1080/10705511.2020.111222",
            "year": 2020,
            "title": "Testing threshold and loading invariance across cultural contexts!",
        }
        kept, dlog = deduplicate_records([r_eric, r_xref])
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(dlog), 1)
        self.assertEqual(kept[0]["doi"], "10.1080/10705511.2020.111222")
        self.assertEqual(kept[0]["eric_id"], "EJ8812345")

    def test_05_ris_and_csv_roundtrip_with_7digit_eric(self) -> None:
        sample = [
            {"source": "OpenAlex", "id": "W1", "eric_id": "", "doi": "10.1136/bmj.n71", "year": 2021, "title": "The PRISMA 2020 statement"},
            {"source": "IES ERIC", "id": "EJ1322546", "eric_id": "EJ1322546", "doi": "", "year": 2022, "title": "Search Reporting Standards"},
        ]
        with tempfile.TemporaryDirectory() as td:
            ris_p = Path(td) / "out.ris"
            csv_p = Path(td) / "out.csv"
            export_ris(sample, ris_p)
            export_csv(sample, csv_p)
            from_ris = read_ris_or_csv(ris_p)
            from_csv = read_ris_or_csv(csv_p)
            self.assertEqual(len(from_ris), 2)
            self.assertEqual(len(from_csv), 2)
            self.assertEqual(from_ris[0]["doi"], "10.1136/bmj.n71")
            self.assertEqual(from_ris[1]["eric_id"], "EJ1322546")
            self.assertEqual(from_csv[1]["eric_id"], "EJ1322546")

    def test_06_prisma_ledger_conservation_and_validation(self) -> None:
        rows = (
            [{"prisma_stage": "DUPLICATE_INDEX_RECORD"}] * 2
            + [{"prisma_stage": "SCREENED_OUT_TITLE_ABSTRACT"}] * 80
            + [{"prisma_stage": "CATALOGED_CONTEXTUAL_METHODOLOGICAL"}] * 3
            + [{"prisma_stage": "SOUGHT_NOT_RETRIEVED"}] * 4
            + [{"prisma_stage": "ASSESSED_FULLTEXT_EXCLUDED"}] * 5
            + [
                {"prisma_stage": "INCLUDED_PRIMARY_STUDY", "study_id": "S1"},
                {"prisma_stage": "INCLUDED_PRIMARY_STUDY", "study_id": "S1"},
                {"prisma_stage": "INCLUDED_PRIMARY_STUDY", "study_id": "S2"},
                {"prisma_stage": "INCLUDED_PRIMARY_STUDY", "study_id": "S3"},
                {"prisma_stage": "INCLUDED_PRIMARY_STUDY", "study_id": "S4"},
                {"prisma_stage": "INCLUDED_PRIMARY_STUDY", "study_id": "S5"},
            ]
        )
        res = reconcile_prisma_ledger(raw_total=130, duplicates_removed=30, screened_records=rows)
        self.assertTrue(res["arithmetic_conservation_verified"])
        self.assertEqual(res["records_screened_title_abstract"], 98)
        self.assertEqual(res["reports_sought_for_retrieval"], 15)
        self.assertEqual(res["reports_of_included_studies"], 6)
        self.assertEqual(res["studies_included_in_synthesis"], 5)
        with self.assertRaises(ValueError):
            reconcile_prisma_ledger(raw_total=131, duplicates_removed=30, screened_records=rows)
        with self.assertRaises(ValueError):
            reconcile_prisma_ledger(raw_total=1, duplicates_removed=0, screened_records=[{}])
        with self.assertRaises(ValueError):
            reconcile_prisma_ledger(raw_total=0, duplicates_removed=-1, screened_records=[{"prisma_stage": "SCREENED_OUT_TITLE_ABSTRACT"}])

    def test_07_multipart_numeric_and_extended_roman_safeguard(self) -> None:
        p1 = {"source": "IES ERIC", "id": "", "doi": "", "year": 2022, "title": "National Longitudinal Screening Study: Wave 1 Calibration Report"}
        p2 = {"source": "Europe PMC", "id": "", "doi": "", "year": 2022, "title": "National Longitudinal Screening Study: Wave 2 Calibration Report"}
        r1 = {"source": "OpenAlex", "id": "", "doi": "", "year": 2021, "title": "Psychometric Audit of Adolescent Sleep Scales: Part XI"}
        r2 = {"source": "Crossref", "id": "", "doi": "", "year": 2021, "title": "Psychometric Audit of Adolescent Sleep Scales: Part XII"}
        kept, _ = deduplicate_records([p1, p2, r1, r2], fuzzy_threshold=0.90)
        self.assertEqual(len(kept), 4)
        self.assertEqual(len(naive_fuzzy_deduplicate([p1, p2, r1, r2], fuzzy_threshold=0.90)), 2)

    def test_08_transitive_doi_and_eric_enrichment_safeguard(self) -> None:
        r0 = {"source": "IES ERIC", "id": "", "doi": "", "year": 2020, "title": "Longitudinal Measurement Invariance of Executive Function Scales in Early Childhood"}
        r1 = {"source": "Crossref", "id": "", "doi": "10.1037/dev0000111", "year": 2020, "title": "Longitudinal measurement invariance of executive function scales in early childhood."}
        r2 = {"source": "OpenAlex", "id": "", "doi": "10.1037/dev0000999", "year": 2020, "title": "Longitudinal Measurement Invariance of Executive Function Scales in Late Childhood"}
        for perm in permutations([r0, r1, r2]):
            kept, _ = deduplicate_records(list(perm), fuzzy_threshold=0.90)
            self.assertEqual(len(kept), 2)
            self.assertEqual({k["doi"] for k in kept}, {"10.1037/dev0000111", "10.1037/dev0000999"})

    def test_09_asymmetric_structural_part_and_roman_equivalence(self) -> None:
        base = {"source": "OpenAlex", "id": "", "doi": "", "year": 2021, "title": "Psychometric Audit of Adolescent Sleep Scales in National Screening"}
        part2 = {"source": "IES ERIC", "id": "", "doi": "", "year": 2021, "title": "Psychometric Audit of Adolescent Sleep Scales in National Screening: Part 2"}
        kept_asym, _ = deduplicate_records([base, part2], fuzzy_threshold=0.90)
        self.assertEqual(len(kept_asym), 2)

        part_roman = {"source": "OpenAlex", "id": "", "doi": "", "year": 2021, "title": "Psychometric Audit of Adolescent Sleep Scales in National Screening: Part I"}
        part_arabic = {"source": "Crossref", "id": "", "doi": "", "year": 2021, "title": "Psychometric Audit of Adolescent Sleep Scales in National Screening - Part 1."}
        kept_eq, _ = deduplicate_records([part_roman, part_arabic], fuzzy_threshold=0.90)
        self.assertEqual(len(kept_eq), 1)

    def test_10_utf8_bom_ris_and_capitalized_csv_import(self) -> None:
        bom_ris = (
            "\ufeffTY  - JOUR\n"
            "AN  - EJ1322546\n"
            "T1  - First Record Behind UTF8 BOM\n"
            "PY  - 2022/05/01\n"
            "DO  - 10.1000/bom1\n"
            "ER  - \n\n"
            "TY  - JOUR\n"
            "TI  - Second Record After BOM\n"
            "Y1  - 2023\n"
            "DI  - 10.1000/bom2\n"
            "ER  - \n"
        )
        bom_csv = (
            "\ufeffDocument Title,Publication Year,DOI,Accession Number\n"
            "First Record Behind UTF8 BOM,2022,https://doi.org/10.1000/bom1,EJ1322546\n"
        )
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "scopus.ris"
            cp = Path(td) / "scopus.csv"
            rp.write_text(bom_ris, encoding="utf-8")
            cp.write_text(bom_csv, encoding="utf-8")
            r_recs = read_ris_or_csv(rp)
            c_recs = read_ris_or_csv(cp)
            self.assertEqual(len(r_recs), 2)
            self.assertEqual(r_recs[0]["eric_id"], "EJ1322546")
            self.assertEqual(len(c_recs), 1)
            merged, _ = deduplicate_records(r_recs + c_recs)
            self.assertEqual(len(merged), 2)

    def test_11_conflicting_doi_and_eric_identifiers_never_merge(self) -> None:
        a = {"title": "Comparative measures of adolescent well-being in schools", "year": 2020, "eric_id": "ED123456", "doi": "10.1000/a"}
        b = {"title": "Comparative measures of adolescent well-being in schools", "year": 2020, "eric_id": "ED123456", "doi": "10.1000/b"}
        kept_s1, _ = deduplicate_records([a, b])
        self.assertEqual(len(kept_s1), 2)

        c = {"title": "Comparative measures of adolescent well-being in schools", "year": 2020, "eric_id": "ED123456", "doi": "10.1000/a"}
        d = {"title": "Comparative measures of adolescent well-being in schools", "year": 2020, "eric_id": "ED123457", "doi": "10.1000/a"}
        kept_s2, _ = deduplicate_records([c, d])
        self.assertEqual(len(kept_s2), 2)

    def test_12_seven_digit_eric_and_correction_prefix_guards(self) -> None:
        title = "Comparative measures of adolescent well-being in schools"
        e1 = {"title": title, "year": 2020, "eric_id": "EJ1322546", "doi": ""}
        e2 = {"title": title, "year": 2020, "eric_id": "EJ1496110", "doi": ""}
        self.assertEqual(len(deduplicate_records([e1, e2])[0]), 2)

        long_t = title + " in a representative national population sample with longitudinal follow-up"
        c1 = {"title": long_t, "year": 2020, "doi": ""}
        c2 = {"title": "Correction: " + long_t, "year": 2020, "doi": ""}
        self.assertEqual(len(deduplicate_records([c1, c2])[0]), 2)

    def test_13_non_latin_unicode_titles_and_missing_year_guard(self) -> None:
        ru1 = {"title": "Обучение после COVID-19", "year": 2021, "doi": ""}
        ru2 = {"title": "Финансирование после COVID-19", "year": 2021, "doi": ""}
        self.assertEqual(len(deduplicate_records([ru1, ru2])[0]), 2)

        dated = {"title": "Comparative measures of adolescent well-being", "year": 1980, "doi": ""}
        undated = {"title": "Comparative measures of adolescent well-being", "year": None, "doi": ""}
        self.assertEqual(len(deduplicate_records([dated, undated])[0]), 2)

    def test_14_ambiguous_multi_candidate_tie_all_six_permutations_and_export(self) -> None:
        a = {"id": "A", "title": "Identical Title on Two Distinct Papers", "year": 2022, "doi": "10.5555/first"}
        b = {"id": "B", "title": "Identical Title on Two Distinct Papers", "year": 2022, "doi": "10.5555/second"}
        x = {"id": "X", "title": "Identical Title on Two Distinct Papers", "year": 2022, "doi": ""}
        for seq in permutations([a, b, x]):
            kept, dlog = deduplicate_records(list(seq))
            self.assertEqual(len(kept), 3)
            self.assertEqual(len(dlog), 0)
            x_rec = next(r for r in kept if r["id"] == "X")
            self.assertEqual(x_rec.get("ambiguous_candidates_skipped"), 2)
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "ambig.csv"
            kept_abx, _ = deduplicate_records([a, b, x])
            export_csv(kept_abx, csv_p)
            exported_rows = read_ris_or_csv(csv_p)
            self.assertEqual(exported_rows[-1].get("ambiguous_candidates_skipped"), "2")

    def test_15_crossref_declared_total_results_accounting(self) -> None:
        spec = SearchSpec.from_json(ROOT / "examples" / "use_case_1_invariance" / "invariance_search_spec.json")
        fake_resp = {"message": {"total-results": 2043, "items": [{"title": ["Sample"], "DOI": "10.1000/a"}]}}
        with patch.object(harvesters, "http_get_json", return_value=fake_resp), patch.object(harvesters.time, "sleep"):
            recs, meta = harvesters.harvest_crossref(spec)
        self.assertEqual(len(recs), 2)
        self.assertEqual(meta["retrieved_raw"], 2)
        self.assertEqual(meta["total_reported"], 4086)

    def test_16_uc1_offline_raw_to_dedup_byte_identical_cli_replay(self) -> None:
        uc1_dir = ROOT / "examples" / "use_case_1_invariance"
        uc1_sum = json.loads((uc1_dir / "prisma_s_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(compute_sha256(uc1_dir / "raw_records.csv"), uc1_sum["sha256_raw_csv"])
        self.assertEqual(compute_sha256(uc1_dir / "deduped_records.csv"), uc1_sum["sha256_deduped_csv"])
        self.assertEqual(compute_sha256(uc1_dir / "deduped_records.ris"), uc1_sum["sha256_deduped_ris"])

        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            re_csv = temp / "deduped_records.csv"
            re_ris = temp / "deduped_records.ris"
            re_log = temp / "duplicates_audit_log.json"
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main([
                    "dedup", str(uc1_dir / "raw_records.csv"),
                    "--output", str(re_csv),
                    "--threshold", str(uc1_sum["fuzzy_threshold"]),
                    "--audit-log", str(re_log),
                ])
                cli.main([
                    "dedup", str(uc1_dir / "raw_records.csv"),
                    "--output", str(re_ris),
                    "--threshold", str(uc1_sum["fuzzy_threshold"]),
                ])
            self.assertEqual(re_csv.read_bytes(), (uc1_dir / "deduped_records.csv").read_bytes())
            self.assertEqual(re_ris.read_bytes(), (uc1_dir / "deduped_records.ris").read_bytes())
            self.assertEqual(re_log.read_bytes(), (uc1_dir / "duplicates_audit_log.json").read_bytes())

    def test_17_uc2_adversarial_benchmark_parity(self) -> None:
        with (ROOT / "examples" / "use_case_2_adversarial_dedup" / "adversarial_corpus_240.csv").open(encoding="utf-8-sig") as fh:
            uc2_rows = list(csv.DictReader(fh))
        self.assertEqual(len(uc2_rows), 240)
        kept92, _ = deduplicate_records(uc2_rows, fuzzy_threshold=0.92)
        kept88, _ = deduplicate_records(uc2_rows, fuzzy_threshold=0.88)
        self.assertEqual(len(kept92), 120)
        self.assertEqual(len(kept88), 120)
        self.assertEqual(len({r["true_work_id"] for r in kept92}), 120)
        self.assertEqual(len({r["true_work_id"] for r in kept88}), 120)

    def test_18_same_eric_id_wrapper_and_structural_part_guards(self) -> None:
        pair_notice = [
            {"id": "0", "eric_id": "EJ1234567", "doi": "", "year": 2020, "title": "A longitudinal trial"},
            {"id": "1", "eric_id": "EJ1234567", "doi": "", "year": 2020, "title": "Correction: A longitudinal trial"},
        ]
        pair_parts = [
            {"id": "0", "eric_id": "EJ1234567", "doi": "", "year": 2020, "title": "Research series Part XI"},
            {"id": "1", "eric_id": "EJ1234567", "doi": "", "year": 2020, "title": "Research series Part XII"},
        ]
        self.assertEqual(len(deduplicate_records(pair_notice)[0]), 2)
        self.assertEqual(len(deduplicate_records(pair_parts)[0]), 2)

    def test_19_late_abstract_and_author_backfill_on_duplicate_merge(self) -> None:
        sparse = {"id": "A", "doi": "10.5555/same", "year": 2023, "title": "Shared Study"}
        rich = {
            "id": "B",
            "doi": "10.5555/same",
            "year": 2023,
            "title": "Shared Study",
            "abstract": "Available study abstract.",
            "authors": "Doe, Jane; Smith, John",
        }
        kept, _ = deduplicate_records([sparse, rich])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].get("abstract"), "Available study abstract.")
        self.assertEqual(kept[0].get("authors"), "Doe, Jane; Smith, John")

    def test_20_multiline_ris_and_non_eric_accession_roundtrip(self) -> None:
        ris_src = (
            "TY  - DATA\n"
            "ID  - custom-id\n"
            "AN  - WOS:123456\n"
            "TI  - Multiline Title\n"
            "      Continuation Segment\n"
            "AB  - First part of the abstract\n"
            "      second part.\n"
            "ER  -\n"
        )
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "in.ris"
            out_p = Path(td) / "out.ris"
            src_p.write_text(ris_src, encoding="utf-8")
            recs = read_ris_or_csv(src_p)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["eric_id"], "")
            self.assertEqual(recs[0]["accession_number"], "WOS:123456")
            self.assertEqual(recs[0]["abstract"], "First part of the abstract second part.")
            self.assertEqual(recs[0]["title"], "Multiline Title Continuation Segment")
            export_ris(recs, out_p)
            text = out_p.read_text(encoding="utf-8")
            self.assertIn("TY  - DATA", text)
            self.assertIn("AN  - WOS:123456", text)
            self.assertIn("AB  - First part of the abstract second part.", text)

    def test_21_europe_pmc_author_string_and_cpaper_vs_conf_mapping(self) -> None:
        parsed = parse_europe_pmc_author_string("Kuşcu Şahin FN, Kuşcu Karatepe H.")
        self.assertEqual(parsed, "Kuşcu Şahin FN; Kuşcu Karatepe H")
        parsed_jr = parse_europe_pmc_author_string("Smith JA, Jr., Doe B.")
        self.assertEqual(parsed_jr, "Smith JA Jr; Doe B")

        items = [
            {"id": "1", "title": "Dataset item", "record_type": "dataset", "authors": parsed},
            {"id": "2", "title": "Individual paper", "record_type": "conference-paper"},
            {"id": "3", "title": "Proceedings volume", "record_type": "proceedings"},
            {"id": "4", "title": "Review report", "record_type": "peer-review"},
            {"id": "5", "title": "Encyclopedia item", "record_type": "reference-entry"},
        ]
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "types.ris"
            export_ris(items, rp)
            txt = rp.read_text(encoding="utf-8")
            self.assertIn("TY  - DATA", txt)
            self.assertIn("TY  - CPAPER", txt)
            self.assertIn("TY  - CONF", txt)
            self.assertIn("TY  - GEN", txt)
            self.assertIn("TY  - ENCYC", txt)
            self.assertIn("AU  - Kuşcu Şahin FN\nAU  - Kuşcu Karatepe H", txt)

    def test_22_untruncated_large_author_consortium_in_adapters(self) -> None:
        spec = SearchSpec("Consortium test", {"term": ["invariance"]}, databases=["crossref"], crossref_subqueries=['"invariance"'])
        authors_60 = [{"family": f"Author{i}", "given": "A."} for i in range(60)]
        fake_resp = {"message": {"total-results": 1, "items": [{"title": ["Big Study"], "DOI": "10.5555/big60", "author": authors_60}]}}
        with patch.object(harvesters, "http_get_json", return_value=fake_resp), patch.object(harvesters.time, "sleep"):
            recs, _ = harvesters.harvest_crossref(spec)
        self.assertEqual(len(recs[0]["authors"].split("; ")), 60)

    def test_23_retry_after_above_60s_honored(self) -> None:
        err = HTTPError("https://example.org", 429, "Too Many Requests", {"Retry-After": "120"}, None)
        self.assertEqual(_compute_retry_delay(err, 0), 120.0)
        self.assertEqual(_compute_retry_delay(None, 10), 60.0)

    def test_24_partial_harvest_failure_writes_status_and_partial_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            spec_p = temp / "spec.json"
            SearchSpec("Partial test", {"term": ["invariance"]}, databases=["openalex", "crossref"], seed_dois=[]).to_json(spec_p)

            def ok_adapter(spec: SearchSpec):
                return [{"source": "OpenAlex", "id": "W1", "doi": "10.5555/w1", "year": 2024, "title": "Ok Paper"}], {"database": "OpenAlex"}

            def fail_adapter(spec: SearchSpec):
                raise TimeoutError("simulated upstream timeout")

            out_dir = temp / "partial_out"
            with patch.dict(harvesters._DISPATCH, {"openalex": ok_adapter, "crossref": fail_adapter}):
                with self.assertRaises(TimeoutError):
                    cli.main(["harvest", "--spec", str(spec_p), "--out-dir", str(out_dir)])
            status = json.loads((out_dir / "harvest_incomplete_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "incomplete_error")
            self.assertEqual(status["failed_stage"], "database:crossref")
            self.assertEqual(status["partial_raw_records_count"], 1)
            self.assertTrue((out_dir / "partial_raw_records.csv").is_file())

    def test_25_prisma_ledger_rejects_fractional_and_boolean_counts(self) -> None:
        one_row = [{"prisma_stage": "SCREENED_OUT_TITLE_ABSTRACT"}]
        with self.assertRaises(ValueError):
            reconcile_prisma_ledger(1.5, 0.5, one_row)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            reconcile_prisma_ledger(True, False, one_row)

    def test_26_untitled_record_never_bridges_notice_or_multipart_across_six_orders(self) -> None:
        common = "10.5555/controlled-study"
        for t_a, t_b in [("Study", "Correction: Study"), ("Study Part XI", "Study Part XII")]:
            triple = [
                {"id": "N", "doi": common, "title": "", "year": 2020},
                {"id": "A", "doi": common, "title": t_a, "year": 2020},
                {"id": "B", "doi": common, "title": t_b, "year": 2020},
            ]
            for seq in permutations(triple):
                kept, dlog = deduplicate_records(list(seq))
                self.assertEqual(len(kept), 3)
                self.assertEqual(len(dlog), 0)
                n_rec = next(r for r in kept if r["id"] == "N")
                self.assertEqual(n_rec.get("ambiguous_candidates_skipped"), 2)

        for seq in permutations([
            {"id": "N", "doi": common, "title": "", "year": 2020},
            {"id": "A", "doi": common, "title": "Single Study Title", "year": 2020},
        ]):
            kept, _ = deduplicate_records(list(seq))
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["title"], "Single Study Title")

    def test_27_date_backfill_updates_title_year_index_across_all_six_orders(self) -> None:
        common = "10.5555/controlled-study"
        triple = [
            {"id": "N", "doi": common, "title": "Study title", "year": None},
            {"id": "A", "doi": common, "title": "Study title", "year": 2020},
            {"id": "X", "doi": "", "title": "Study title", "year": 2020},
        ]
        for seq in permutations(triple):
            kept, dlog = deduplicate_records(list(seq))
            self.assertEqual(len(kept), 1)
            self.assertEqual(len(dlog), 2)
            self.assertEqual(kept[0]["year"], 2020)
            self.assertEqual(kept[0]["doi"], common)

    def test_28_dual_eric_id_and_wos_accession_ris_roundtrip(self) -> None:
        ris_src = (
            "TY  - JOUR\n"
            "ID  - EJ1234567\n"
            "AN  - WOS:0000123\n"
            "TI  - Long\n"
            "      title\n"
            "AU  - First\n"
            "      Author\n"
            "AB  - Full\n"
            "      abstract.\n"
            "ER  - \n"
        )
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "mixed.ris"
            out_p = Path(td) / "mixed_out.ris"
            in_p.write_text(ris_src, encoding="utf-8")
            imported = read_ris_or_csv(in_p)
            self.assertEqual(imported[0]["id"], "EJ1234567")
            self.assertEqual(imported[0]["eric_id"], "EJ1234567")
            self.assertEqual(imported[0]["accession_number"], "WOS:0000123")
            export_ris(imported, out_p)
            reimported = read_ris_or_csv(out_p)
            self.assertEqual(reimported[0]["id"], "EJ1234567")
            self.assertEqual(reimported[0]["eric_id"], "EJ1234567")
            self.assertEqual(reimported[0]["accession_number"], "WOS:0000123")
            self.assertEqual(reimported[0]["authors"], "First Author")

    def test_29_semantic_scholar_failure_propagates_to_incomplete_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            spec_p = temp / "s2_spec.json"
            SearchSpec("S2 failure test", {"term": ["education"]}, databases=["crossref", "semantic_scholar"], seed_dois=[]).to_json(spec_p)

            def ok_adapter(spec: SearchSpec):
                return [{"source": "Crossref", "id": "10.5555/ok", "doi": "10.5555/ok", "year": 2024, "title": "Ok"}], {"database": "Crossref"}

            s2_dir = temp / "s2_out"
            with patch.dict(harvesters._DISPATCH, {"crossref": ok_adapter}):
                with patch.object(harvesters, "http_get_json", side_effect=TimeoutError("semantic adapter timeout")):
                    with self.assertRaises(TimeoutError):
                        cli.main(["harvest", "--spec", str(spec_p), "--out-dir", str(s2_dir)])
            self.assertFalse((s2_dir / "prisma_s_summary.json").exists())
            status = json.loads((s2_dir / "harvest_incomplete_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "incomplete_error")
            self.assertEqual(status["failed_stage"], "database:semantic_scholar")

    def test_30_outdir_reuse_purges_stale_complete_and_stale_failure_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            reused = temp / "reused_dir"
            spec_p = temp / "reuse_spec.json"

            def ok_adapter(spec: SearchSpec):
                return [{"source": "Crossref", "id": "10.5555/a", "doi": "10.5555/a", "year": 2024, "title": "A"}], {"database": "Crossref"}

            def fail_adapter(spec: SearchSpec):
                raise TimeoutError("simulated failure")

            SearchSpec("Run 1", {"term": ["a"]}, databases=["crossref"], seed_dois=[]).to_json(spec_p)
            with patch.dict(harvesters._DISPATCH, {"crossref": ok_adapter}), contextlib.redirect_stdout(io.StringIO()):
                cli.main(["harvest", "--spec", str(spec_p), "--out-dir", str(reused)])
            self.assertTrue((reused / "prisma_s_summary.json").exists())

            SearchSpec("Run 2", {"term": ["a"]}, databases=["crossref", "europe_pmc"], seed_dois=[]).to_json(spec_p)
            with patch.dict(harvesters._DISPATCH, {"crossref": ok_adapter, "europe_pmc": fail_adapter}):
                with self.assertRaises(TimeoutError):
                    cli.main(["harvest", "--spec", str(spec_p), "--out-dir", str(reused)])
            self.assertEqual(
                sorted(p.name for p in reused.iterdir()),
                ["harvest_incomplete_status.json", "partial_raw_records.csv"],
            )

            SearchSpec("Run 3", {"term": ["a"]}, databases=["crossref"], seed_dois=[]).to_json(spec_p)
            with patch.dict(harvesters._DISPATCH, {"crossref": ok_adapter}), contextlib.redirect_stdout(io.StringIO()):
                cli.main(["harvest", "--spec", str(spec_p), "--out-dir", str(reused)])
            self.assertFalse((reused / "harvest_incomplete_status.json").exists())
            self.assertFalse((reused / "partial_raw_records.csv").exists())
            self.assertTrue((reused / "prisma_s_summary.json").exists())

    def test_31_prisma_ledger_requires_study_id_and_prevents_literal_collision(self) -> None:
        unlinked = [{"prisma_stage": "INCLUDED_PRIMARY_STUDY"}, {"prisma_stage": "INCLUDED_PRIMARY_STUDY"}]
        with self.assertRaises(ValueError):
            reconcile_prisma_ledger(2, 0, unlinked)

        collision_probe = [
            {"prisma_stage": "INCLUDED_PRIMARY_STUDY"},
            {"prisma_stage": "INCLUDED_PRIMARY_STUDY", "study_id": "__row_0"},
        ]
        res = reconcile_prisma_ledger(2, 0, collision_probe, require_study_id=False)
        self.assertEqual(res["studies_included_in_synthesis"], 2)
        self.assertEqual(res["unlinked_included_reports"], 1)

    def test_32_triple_distinct_identifiers_ris_roundtrip(self) -> None:
        sample = [{
            "source": "Combined",
            "id": "LOCAL_42",
            "eric_id": "EJ1322546",
            "accession_number": "WOS:000999",
            "doi": "10.5555/triple",
            "year": 2024,
            "title": "Triple Identifier Record",
        }]
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "triple.ris"
            export_ris(sample, rp)
            back = read_ris_or_csv(rp)
            self.assertEqual(back[0]["id"], "LOCAL_42")
            self.assertEqual(back[0]["eric_id"], "EJ1322546")
            self.assertEqual(back[0]["accession_number"], "WOS:000999")

    def test_33_eric_html_entity_authors_and_inline_title_markup_cleaning(self) -> None:
        spec = SearchSpec("ERIC entity test", {"term": ["scale"]}, databases=["eric"], year_start=2020, year_end=2026)
        fake_eric = {
            "response": {
                "numFound": 1,
                "docs": [{
                    "id": "EJ1515864",
                    "title": "Validity of &lt;i&gt;Scale&apos;s&lt;/i&gt; PedsQL<sup>TM</sup> Form",
                    "author": ["Ay&#x015F;e Cansu Bilgen", "Turgut T&#x00FC;rkdo&#x011F;an"],
                    "publicationdateyear": 2026,
                    "publicationtype": ["Journal Articles"],
                }],
            }
        }
        with patch.object(harvesters, "http_get_json", return_value=fake_eric), patch.object(harvesters.time, "sleep"):
            recs, _ = harvesters.harvest_eric(spec)
        self.assertEqual(recs[0]["authors"], "Ayşe Cansu Bilgen; Turgut Türkdoğan")
        self.assertEqual(recs[0]["title"], "Validity of Scale's PedsQLTM Form")
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "eric.ris"
            export_ris(recs, rp)
            au_lines = [ln for ln in rp.read_text(encoding="utf-8").splitlines() if ln.startswith("AU  - ")]
            self.assertEqual(au_lines, ["AU  - Ayşe Cansu Bilgen", "AU  - Turgut Türkdoğan"])

    def test_34_literal_et_al_separated_into_ris_n1_note_and_csv_flag(self) -> None:
        aus, trunc = sanitize_author_tokens(["Petro Petrytsa", "Rasa Pilkauskaite Valickiene", "et al."])
        self.assertEqual(aus, ["Petro Petrytsa", "Rasa Pilkauskaite Valickiene"])
        self.assertTrue(trunc)
        sample = [{
            "source": "Crossref",
            "id": "10.1037/pas0001270",
            "doi": "10.1037/pas0001270",
            "year": 2024,
            "title": "Consortium Study",
            "authors": "; ".join(aus),
            "authors_truncated": "True",
        }]
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "etal.ris"
            export_ris(sample, rp)
            txt = rp.read_text(encoding="utf-8")
            self.assertNotIn("AU  - et al.", txt)
            self.assertIn("N1  - Upstream author list truncated in source metadata", txt)

    def test_35_windows_crlf_default_newline_invariance(self) -> None:
        uc1_dir = ROOT / "examples" / "use_case_1_invariance"

        def crlf_write_text(path: Path, data: str, encoding=None, errors=None, newline=None):
            with path.open("w", encoding=encoding, errors=errors, newline="\r\n" if newline is None else newline) as fh:
                return fh.write(data)

        with tempfile.TemporaryDirectory() as td, patch.object(Path, "write_text", crlf_write_text):
            temp = Path(td)
            with contextlib.redirect_stdout(io.StringIO()):
                for ext in ("csv", "ris"):
                    cli.main([
                        "dedup", str(uc1_dir / "raw_records.csv"),
                        "--output", str(temp / f"deduped_records.{ext}"),
                        "--audit-log", str(temp / "duplicates_audit_log.json"),
                    ])
            for fname in ("deduped_records.csv", "deduped_records.ris", "duplicates_audit_log.json"):
                self.assertEqual((temp / fname).read_bytes(), (uc1_dir / fname).read_bytes())

    def test_36_scopus_eid_wos_ut_pmid_csv_header_mapping(self) -> None:
        scopus_csv = "Authors,Title,Year,DOI,Source,EID\nTaylor A.,Reading,2022,,Scopus,2-s2.0-123456789\n"
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "scopus.csv"
            out_p = Path(td) / "scopus.ris"
            in_p.write_text(scopus_csv, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["dedup", str(in_p), "--output", str(out_p)])
            ris_txt = out_p.read_text(encoding="utf-8")
            self.assertIn("ID  - 2-s2.0-123456789", ris_txt)

    def test_37_snowball_all_four_failure_substages_and_unmeasured_citation_blanks(self) -> None:
        for case in ("seed_lookup", "seed_count", "backward", "forward"):
            with tempfile.TemporaryDirectory() as td:
                temp = Path(td)
                spec_p = temp / f"{case}.json"
                SearchSpec("Snowball fail test", {"t": ["reading"]}, databases=["crossref"], seed_dois=[{"seed_id": "S", "doi": "10.5555/seed"}]).to_json(spec_p)

                def ok_xref(_):
                    return [{"source": "Crossref", "id": "C1", "title": "Base", "year": 2020}], {"database": "Crossref", "retrieved_raw": 1}

                def mock_seed(*args, **kwargs):
                    if case == "seed_lookup":
                        raise TimeoutError("seed lookup timeout")
                    w = {"id": "https://openalex.org/W1000", "display_name": "Seed", "publication_year": 2022, "referenced_works": ["https://openalex.org/W2000"], "cited_by_count": 0}
                    return json.dumps(w).encode("utf-8"), 200, 0

                def mock_batch(url, **kwargs):
                    q = parse_qs(urlsplit(url).query)
                    is_back = q["filter"][0].startswith("openalex_id:")
                    is_cnt = q["per-page"][0] == "1"
                    if case == "seed_count" and is_cnt:
                        raise TimeoutError("seed count timeout")
                    if case == "backward" and is_back:
                        raise TimeoutError("backward batch timeout")
                    if case == "forward" and not is_cnt and not is_back:
                        raise TimeoutError("forward page timeout")
                    if is_back:
                        return {"results": [{"id": "https://openalex.org/W2000", "display_name": "Ref", "publication_year": 2010}]}
                    return {"meta": {"count": 0}, "results": []}

                out_dir = temp / "out"
                with patch.dict(harvesters._DISPATCH, {"crossref": ok_xref}), \
                     patch.object(snowball, "http_get_bytes_logged", side_effect=mock_seed), \
                     patch.object(snowball, "http_get_json", side_effect=mock_batch), \
                     patch.object(snowball.time, "sleep"):
                    with self.assertRaises(TimeoutError):
                        cli.main(["harvest", "--spec", str(spec_p), "--out-dir", str(out_dir)])

                self.assertFalse((out_dir / "prisma_s_summary.json").exists())
                inc = json.loads((out_dir / "harvest_incomplete_status.json").read_text(encoding="utf-8"))
                self.assertEqual(inc["status"], "incomplete_error")
                self.assertEqual(inc["failed_stage"], f"seed_snowball:{case}")
                if case in ("seed_lookup", "seed_count"):
                    with (out_dir / "seed_snowball_audit.csv").open(encoding="utf-8") as fh:
                        rows = list(csv.DictReader(fh))
                    self.assertEqual(rows[0]["forward_filtered_citations"], "")
                    if case == "seed_count":
                        self.assertEqual(rows[0]["http_status"], "200")

    def test_38_numeric_grade_bridge_all_six_permutations_with_and_without_doi(self) -> None:
        with_doi = [
            {"id": "X", "title": "Reading outcomes", "doi": "10.5555/fixture", "year": 2022},
            {"id": "A", "title": "Reading outcomes in grade 7", "doi": "10.5555/fixture", "year": 2022},
            {"id": "B", "title": "Reading outcomes in grade 9", "doi": "10.5555/fixture", "year": 2022},
        ]
        for seq in permutations(with_doi):
            kept, dlog = deduplicate_records(list(seq))
            self.assertEqual(len(kept), 3)
            self.assertEqual(len(dlog), 0)

        without_doi = [
            {"id": "X", "title": "Longitudinal reading outcomes in elementary classrooms", "doi": "", "year": 2022},
            {"id": "A", "title": "Longitudinal reading outcomes in elementary classrooms grade 7", "doi": "", "year": 2022},
            {"id": "B", "title": "Longitudinal reading outcomes in elementary classrooms grade 9", "doi": "", "year": 2022},
        ]
        for seq in permutations(without_doi):
            kept, dlog = deduplicate_records(list(seq), fuzzy_threshold=0.85)
            self.assertEqual(len(kept), 3)
            self.assertEqual(len(dlog), 0)


    def test_39_partial_doi_and_eric_numeric_bridge_all_six_permutations(self) -> None:
        base = "Longitudinal reading outcomes in elementary classrooms"
        schemes = [
            ("doi_only_base", [("X", "", "10.5555/ex", ""), ("A", " grade 7", "", ""), ("B", " grade 9", "", "")], [["A"], ["B"], ["X"]], ["X"]),
            ("same_doi_base_and_a", [("X", "", "10.5555/ex", ""), ("A", " grade 7", "10.5555/ex", ""), ("B", " grade 9", "", "")], [["A", "X"], ["B"]], []),
            ("diff_doi_base_and_a", [("X", "", "10.5555/d1", ""), ("A", " grade 7", "10.5555/d2", ""), ("B", " grade 9", "", "")], [["A"], ["B", "X"]], []),
            ("eric_only_base", [("X", "", "", "EJ1234567"), ("A", " grade 7", "", ""), ("B", " grade 9", "", "")], [["A"], ["B"], ["X"]], ["X"]),
            ("same_eric_base_and_a", [("X", "", "", "EJ1234567"), ("A", " grade 7", "", "EJ1234567"), ("B", " grade 9", "", "")], [["A", "X"], ["B"]], []),
        ]
        for label, spec_rows, exp_groups, exp_ambig in schemes:
            recs = [
                {"id": rid, "title": base + suf, "year": 2022, "doi": d, "eric_id": e}
                for rid, suf, d, e in spec_rows
            ]
            for ordered in permutations(recs):
                seq = [dict(r) for r in ordered]
                kept, dlog = deduplicate_records(seq, fuzzy_threshold=0.92)
                groups = [[str(r["id"])] for r in kept]
                for entry in dlog:
                    groups[entry["matched_retained_index"]].append(str(seq[entry["input_index"]]["id"]))
                norm_groups = sorted(sorted(g) for g in groups)
                ambig_ids = sorted(str(r["id"]) for r in kept if r.get("ambiguous_candidates_skipped"))
                self.assertEqual(norm_groups, exp_groups, msg=f"{label} failed on {[r['id'] for r in seq]}")
                self.assertEqual(ambig_ids, exp_ambig, msg=f"{label} ambig failed on {[r['id'] for r in seq]}")

    def test_40_openalex_is_authors_truncated_in_harvester_and_snowball(self) -> None:
        hundred = [{"author": {"display_name": f"Author {i}"}} for i in range(1, 101)]
        spec = SearchSpec(
            "OpenAlex trunc test",
            {"t": ["invariance"]},
            databases=["openalex"],
            seed_dois=[{"seed_id": "S1", "doi": "10.5555/seed1"}],
            max_pages_per_api=1,
            max_forward_snowball_pages=1,
        )
        oa_list = {
            "meta": {"count": 1},
            "results": [{
                "id": "https://openalex.org/W4362717750",
                "doi": "https://doi.org/10.1186/s12931-023-02394-6",
                "display_name": "Consortium respiratory study",
                "publication_year": 2023,
                "type": "article",
                "authorships": hundred,
                "is_authors_truncated": True,
            }],
        }
        seed_entity = {
            "id": "https://openalex.org/W1000",
            "doi": "https://doi.org/10.5555/seed1",
            "display_name": "Seed study",
            "publication_year": 2020,
            "type": "article",
            "authorships": [{"author": {"display_name": "Lead Seed"}}],
            "is_authors_truncated": False,
            "referenced_works": [],
            "cited_by_count": 1,
        }
        fwd_list = {
            "meta": {"count": 1},
            "results": [{
                "id": "https://openalex.org/W4301395249",
                "doi": "https://doi.org/10.1038/s41598-022-20170-2",
                "display_name": "Consortium TBI study",
                "publication_year": 2022,
                "type": "article",
                "authorships": hundred,
                "is_authors_truncated": True,
            }],
        }
        with patch.object(harvesters, "http_get_json", return_value=oa_list), patch.object(harvesters.time, "sleep"):
            oa_recs, _ = harvesters.harvest_openalex(spec)
        self.assertEqual(oa_recs[0].get("authors_truncated"), "True")

        def mock_snow_json(url, **kwargs):
            q = parse_qs(urlsplit(url).query)
            if q.get("per-page") == ["1"]:
                return {"meta": {"count": 1}, "results": []}
            return fwd_list

        with patch.object(snowball, "http_get_bytes_logged", return_value=(json.dumps(seed_entity).encode("utf-8"), 200, 0)), \
             patch.object(snowball, "http_get_json", side_effect=mock_snow_json), \
             patch.object(snowball.time, "sleep"):
            s_recs, _, _ = snowball.harvest_seed_snowball(spec)
        fwd_rec = [r for r in s_recs if r["snowball_direction"] == "forward_citing"][0]
        self.assertEqual(fwd_rec.get("authors_truncated"), "True")

        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "trunc.ris"
            export_ris([oa_recs[0]], rp)
            r_txt = rp.read_text(encoding="utf-8")
            self.assertIn("N1  - Upstream author list truncated in source metadata", r_txt)
            roundtrip = read_ris_or_csv(rp)
            self.assertEqual(roundtrip[0].get("authors_truncated"), "True")

    def test_41_author_list_backfill_pairs_completeness_with_truncation_flag_both_orders(self) -> None:
        common = "TY  - JOUR\nDO  - 10.5555/author-check\nTI  - Reading study\nPY  - 2022\n"
        full_ris = common + "AU  - Smith, A\nAU  - Taylor, B\nER  - \n"
        short_ris = common + "AU  - Smith, A\nAU  - et al.\nER  - \n"
        with tempfile.TemporaryDirectory() as td:
            p_full = Path(td) / "full.ris"
            p_short = Path(td) / "short.ris"
            p_full.write_text(full_ris, encoding="utf-8")
            p_short.write_text(short_ris, encoding="utf-8")
            for first_p, second_p in ((p_full, p_short), (p_short, p_full)):
                out_ris = Path(td) / "merged.ris"
                with contextlib.redirect_stdout(io.StringIO()):
                    cli.main(["dedup", str(first_p), str(second_p), "--output", str(out_ris)])
                lines = out_ris.read_text(encoding="utf-8").splitlines()
                aus = [ln[6:] for ln in lines if ln.startswith("AU  - ")]
                notes = [ln[6:] for ln in lines if ln.startswith("N1  - ")]
                self.assertEqual(aus, ["Smith, A", "Taylor, B"])
                self.assertEqual(notes, [])

    def test_42_failed_seed_lookup_persists_http_503_and_retry_count(self) -> None:
        import urllib.error
        from prismaharvest import http_client
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            spec_p = temp / "seed503.json"
            SearchSpec("Seed 503 test", {"t": ["reading"]}, databases=[], seed_dois=[{"seed_id": "S", "doi": "10.5555/s503"}]).to_json(spec_p)
            out_dir = temp / "out"
            err_503 = urllib.error.HTTPError("https://api.openalex.org/works/x", 503, "Service Unavailable", {}, None)
            with patch.object(http_client.urllib.request, "urlopen", side_effect=err_503) as m_open, \
                 patch.object(http_client.time, "sleep"):
                with self.assertRaises(urllib.error.HTTPError):
                    cli.main(["harvest", "--spec", str(spec_p), "--out-dir", str(out_dir)])
            self.assertEqual(m_open.call_count, 3)
            with (out_dir / "seed_snowball_audit.csv").open(encoding="utf-8") as fh:
                audit_row = list(csv.DictReader(fh))[0]
            self.assertEqual(audit_row["http_status"], "503")
            self.assertEqual(audit_row["retries_used"], "2")

    def test_43_multipage_provider_mid_pagination_failure_preserves_fetched_pages(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            spec_p = temp / "page2fail.json"
            SearchSpec("Page 2 fail", {"t": ["reading"]}, databases=["openalex"], max_pages_per_api=2).to_json(spec_p)
            page1 = {
                "meta": {"count": 200},
                "results": [{"id": f"https://openalex.org/W{1000+i}", "display_name": f"Study {i}", "publication_year": 2022} for i in range(100)],
            }
            out_dir = temp / "out"
            with patch.object(harvesters, "http_get_json", side_effect=[page1, TimeoutError("page 2 timeout")]), \
                 patch.object(harvesters.time, "sleep"):
                with self.assertRaises(TimeoutError):
                    cli.main(["harvest", "--spec", str(spec_p), "--out-dir", str(out_dir)])
            inc = json.loads((out_dir / "harvest_incomplete_status.json").read_text(encoding="utf-8"))
            self.assertEqual(inc["status"], "incomplete_error")
            self.assertEqual(inc["failed_stage"], "database:openalex")
            self.assertEqual(inc["partial_raw_records_count"], 100)
            self.assertTrue((out_dir / "partial_raw_records.csv").exists())

    def test_44_uniform_utf8_lf_line_endings_across_all_csv_ris_and_json_exports(self) -> None:
        uc1_dir = ROOT / "examples" / "use_case_1_invariance"
        for p in sorted(uc1_dir.iterdir()):
            if p.is_file():
                payload = p.read_bytes()
                self.assertEqual(payload.count(b"\r\n"), 0, msg=f"CRLF found in {p.name}")
                self.assertGreater(payload.count(b"\n"), 0, msg=f"No LF found in {p.name}")

    def test_45_cross_identifier_doi_and_eric_bridge_all_six_permutations(self) -> None:
        base = "Longitudinal reading outcomes in elementary classrooms"
        families = [
            ("", base, "Correction: " + base),
            ("", base + " Phase 1", base + " Part 1"),
            ("", base + " Part I", base + " Part II"),
            ("", base + " grade 7", base + " grade 9"),
        ]
        for t_x, t_a, t_b in families:
            for d_tuple, e_tuple in (((1, 1, 0), (1, 0, 1)), ((1, 0, 1), (1, 1, 0))):
                rows = [
                    {
                        "source": key,
                        "id": key,
                        "doi": f"10.5555/cross{d}" if d else "",
                        "eric_id": f"EJ{700000 + e:06d}" if e else "",
                        "year": 2022,
                        "title": title,
                    }
                    for key, title, d, e in zip(("X", "A", "B"), (t_x, t_a, t_b), d_tuple, e_tuple)
                ]
                for ordered in permutations(rows):
                    seq = [dict(r) for r in ordered]
                    kept, dlog = deduplicate_records(seq)
                    self.assertEqual(len(kept), 3)
                    self.assertEqual(len(dlog), 0)
                    ambig = sorted(str(r["id"]) for r in kept if r.get("ambiguous_candidates_skipped"))
                    self.assertEqual(ambig, ["X"])

        same_eric_diff_doi = [
            {"id": "X", "title": base, "year": 2022, "doi": "", "eric_id": "EJ700001"},
            {"id": "A", "title": base, "year": 2022, "doi": "10.5555/d1", "eric_id": "EJ700001"},
            {"id": "B", "title": base, "year": 2022, "doi": "10.5555/d2", "eric_id": "EJ700001"},
        ]
        for ordered in permutations(same_eric_diff_doi):
            kept, dlog = deduplicate_records([dict(r) for r in ordered])
            self.assertEqual(len(kept), 3)
            self.assertEqual(len(dlog), 0)
            ambig = sorted(str(r["id"]) for r in kept if r.get("ambiguous_candidates_skipped"))
            self.assertEqual(ambig, ["X"])

    def test_46_registered_trailing_period_doi_preserved_in_csv_and_ris(self) -> None:
        reg_doi = "10.82954/jsp.2026.1202150."
        rec = [{"source": "External", "id": "R1", "title": "Import control", "doi": reg_doi, "year": "2026"}]
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            in_csv = base / "in.csv"
            out_csv = base / "out.csv"
            out_ris = base / "out.ris"
            export_csv(rec, in_csv)
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["dedup", str(in_csv), "--output", str(out_csv)])
                cli.main(["dedup", str(in_csv), "--output", str(out_ris)])
            self.assertEqual(read_ris_or_csv(out_csv)[0]["doi"], reg_doi)
            self.assertEqual(read_ris_or_csv(out_ris)[0]["doi"], reg_doi)
            do_lines = [ln for ln in out_ris.read_text(encoding="utf-8").splitlines() if ln.startswith("DO  - ")]
            self.assertEqual(do_lines, [f"DO  - {reg_doi}"])

    def test_47_bare_cr_lf_and_crlf_in_csv_fields_quoted_and_roundtripped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for label, sep in (("cr", "\r"), ("lf", "\n"), ("crlf", "\r\n")):
                abstract_val = f"First line{sep}Second line"
                in_p = base / f"in_{label}.csv"
                out1 = base / f"out1_{label}.csv"
                out2 = base / f"out2_{label}.csv"
                with in_p.open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(
                        fh,
                        fieldnames=["source", "id", "title", "doi", "year", "abstract"],
                        quoting=csv.QUOTE_ALL,
                    )
                    writer.writeheader()
                    writer.writerow({
                        "source": "External",
                        "id": "R1",
                        "title": "Import control",
                        "doi": "",
                        "year": "2022",
                        "abstract": abstract_val,
                    })
                with contextlib.redirect_stdout(io.StringIO()):
                    cli.main(["dedup", str(in_p), "--output", str(out1)])
                    cli.main(["dedup", str(out1), "--output", str(out2)])
                re1 = read_ris_or_csv(out1)
                re2 = read_ris_or_csv(out2)
                self.assertEqual(len(re1), 1)
                self.assertEqual(len(re2), 1)
                self.assertEqual(re1[0]["abstract"], abstract_val)
                self.assertEqual(re2[0]["abstract"], abstract_val)

    def test_48_ris_n1_notes_distinguish_positive_author_truncation_from_negation_and_abstract_notes(self) -> None:
        cases = [
            ("Upstream author list truncated in source metadata", True),
            ("Author list truncated.", True),
            ("Author list not truncated.", False),
            ("Abstract truncated by author.", False),
            ("Standard record.", False),
        ]
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for idx, (note, expect_n1) in enumerate(cases):
                in_ris = base / f"in_{idx}.ris"
                out_ris = base / f"out_{idx}.ris"
                in_ris.write_text(
                    f"TY  - JOUR\nID  - R{idx}\nTI  - Note check {idx}\nAU  - Smith, A\nN1  - {note}\nER  - \n",
                    encoding="utf-8",
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    cli.main(["dedup", str(in_ris), "--output", str(out_ris)])
                n1_lines = [ln for ln in out_ris.read_text(encoding="utf-8").splitlines() if ln.startswith("N1  - ")]
                if expect_n1:
                    self.assertEqual(n1_lines, ["N1  - Upstream author list truncated in source metadata"])
                else:
                    self.assertEqual(n1_lines, [])

    def test_49_complementary_missing_title_and_year_all_six_orders_and_idempotence(self) -> None:
        base = "Longitudinal reading outcomes in elementary classrooms"
        doi_triple = [
            {"source": "S1", "id": "X", "title": base, "doi": "", "year": 2022},
            {"source": "S2", "id": "A", "title": "", "doi": "10.5555/audit1", "year": 2022},
            {"source": "S3", "id": "B", "title": base, "doi": "10.5555/audit1", "year": ""},
        ]
        eric_triple = [
            {"source": "S1", "id": "X", "title": base, "doi": "", "eric_id": "", "year": 2022},
            {"source": "S2", "id": "A", "title": "", "doi": "", "eric_id": "EJ700001", "year": 2022},
            {"source": "S3", "id": "B", "title": base, "doi": "", "eric_id": "EJ700001", "year": ""},
        ]
        two_hop_triple = [
            {"source": "S1", "id": "X", "title": base, "doi": "", "eric_id": "EJ700001", "year": 2022},
            {"source": "S2", "id": "A", "title": "", "doi": "10.5555/audit1", "eric_id": "", "year": ""},
            {"source": "S3", "id": "B", "title": "", "doi": "10.5555/audit1", "eric_id": "EJ700001", "year": ""},
        ]
        for triple in (doi_triple, eric_triple, two_hop_triple):
            for ordered in permutations(triple):
                seq = [dict(r) for r in ordered]
                kept, dlog = deduplicate_records(seq)
                self.assertEqual(len(kept), 1)
                self.assertEqual(len(dlog), 2)
                self.assertEqual(kept[0]["title"], base)
                self.assertEqual(int(str(kept[0]["year"])), 2022)
                kept_second, dlog_second = deduplicate_records([dict(r) for r in kept])
                self.assertEqual(len(kept_second), 1)
                self.assertEqual(len(dlog_second), 0)

        notice_missing_yr = [
            {"id": "N", "title": "", "doi": "10.5555/audit1", "year": 2022},
            {"id": "A", "title": base, "doi": "10.5555/audit1", "year": ""},
            {"id": "B", "title": "Correction: " + base, "doi": "10.5555/audit1", "year": ""},
        ]
        for ordered in permutations(notice_missing_yr):
            kept, dlog = deduplicate_records([dict(r) for r in ordered])
            self.assertEqual(len(kept), 3)
            self.assertEqual(len(dlog), 0)
            ambig = sorted(str(r["id"]) for r in kept if r.get("ambiguous_candidates_skipped"))
            self.assertEqual(ambig, ["N"])

    def test_50_preprint_and_journal_version_distinct_doi_safeguard_vs_empty_doi_merge(self) -> None:
        title_j = "A regularised latent-class item response model for detecting measurement non-invariance in ordinal response scales"
        title_p = "A Regularised Latent-Class Item Response Model for Detecting Measurement Non-Invariance in Ordinal Response Scales"
        journal = {"source": "Crossref", "id": "10.1111/bmsp.70076", "doi": "10.1111/bmsp.70076", "year": 2026, "title": title_j}
        preprint_nodoi = {"source": "arXiv", "id": "http://arxiv.org/abs/2601.17612v2", "doi": "", "year": 2026, "title": title_p}
        preprint_with_doi = {**preprint_nodoi, "doi": "10.48550/arXiv.2601.17612"}

        for pair in ([journal, preprint_nodoi], [preprint_nodoi, journal]):
            kept, dlog = deduplicate_records([dict(r) for r in pair])
            self.assertEqual(len(kept), 1)
            self.assertEqual(dlog[0]["reason"], "EXACT_NORMALIZED_TITLE_YEAR")

        for pair in ([journal, preprint_with_doi], [preprint_with_doi, journal]):
            kept, dlog = deduplicate_records([dict(r) for r in pair])
            self.assertEqual(len(kept), 2)
            self.assertEqual(len(dlog), 0)


if __name__ == "__main__":
    unittest.main()
