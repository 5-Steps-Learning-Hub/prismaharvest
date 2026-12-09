"""Rule-guarded deterministic deduplication and upstream text/author normalization."""
from __future__ import annotations

import difflib
import html
import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Set, Tuple

_VALID_DOI_RE = re.compile(r"^10\.\d{4,9}(?:\.\d+)*/\S+$")
_ERIC_ID_RE = re.compile(r"^(?:ED|EJ)\d{6,8}$", re.I)

_INLINE_MARKUP_RE = re.compile(
    r"</?(?:i|b|u|em|strong|sup|sub|scp|small|span|font)\b[^>]*>", re.I
)
_ET_AL_TOKEN_RE = re.compile(
    r"^(?:et\s+al\.?|al\.?,\s*et\.?|and\s+others|\.\.\.|…)$", re.I
)
_TRAILING_ET_AL_RE = re.compile(r"(?:,?\s+et\s+al\.?)$", re.I)

_WRAPPER_PREFIX_RE = re.compile(
    r"^(?:critique|comment|comments|commentary|reply|author\s+reply|authors\s+reply|"
    r"author\s+s\s+reply|response|rejoinder|corrigendum|erratum|errata|"
    r"correction|corrections|author\s+correction|publisher\s+correction|"
    r"addendum|retraction|retracted|withdrawal|withdrawn|expression\s+of\s+concern|"
    r"book\s+review|letter\s+to\s+the\s+editor|editorial)\b"
)

_ROMAN_REGEX = re.compile(
    r"^m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})$"
)
_ROMAN_VALS = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}

_STRUCTURAL_MARKER_RE = re.compile(
    r"\b(part|study|phase|wave|experiment|volume|vol|paper|stage|report|section|chapter|supplement|appendix)\s+"
    r"(\d+|[ivxlcdm]+)\b"
)
_NON_YEAR_DIGIT_RE = re.compile(r"\b\d+\b")
_AUTHOR_SUFFIX_NORM = frozenset({"jr", "sr", "ii", "iii", "iv", "2nd", "3rd", "4th"})


def clean_upstream_text(raw_value: Optional[str]) -> str:
    """Decode HTML character entities and strip inline formatting tags (<i>, <sup>, <sub>, etc.)."""
    if not raw_value:
        return ""
    decoded = html.unescape(html.unescape(str(raw_value)))
    without_tags = _INLINE_MARKUP_RE.sub("", decoded)
    return re.sub(r"[\r\n]+", " ", without_tags).strip()


def sanitize_author_tokens(tokens: Sequence[str]) -> Tuple[List[str], bool]:
    """Decode HTML entities in individual author names and separate 'et al.' truncation markers."""
    cleaned: List[str] = []
    truncated = False
    for raw_tok in tokens:
        tok = clean_upstream_text(raw_tok).strip()
        if not tok:
            continue
        if _ET_AL_TOKEN_RE.fullmatch(tok):
            truncated = True
            continue
        if _TRAILING_ET_AL_RE.search(tok):
            tok = _TRAILING_ET_AL_RE.sub("", tok).strip()
            truncated = True
            if not tok:
                continue
        tok = tok.replace(";", ",").strip()
        if tok:
            cleaned.append(tok)
    return cleaned, truncated


def _is_truthy_trunc(val: object) -> bool:
    return str(val or "").strip().lower() in ("true", "1", "yes")


def _extract_author_list_and_trunc(rec: Dict[str, object]) -> Tuple[List[str], bool, str]:
    raw_au = str(rec.get("authors") or "").strip()
    flag = _is_truthy_trunc(rec.get("authors_truncated"))
    if not raw_au:
        return [], flag, ""
    unescaped = clean_upstream_text(raw_au) if ("&#" in raw_au or "&amp;" in raw_au) else raw_au
    tokens, saw_etal = sanitize_author_tokens(unescaped.split(";"))
    return tokens, (flag or saw_etal), "; ".join(tokens)


def _norm_alpha_words(text: str) -> List[str]:
    decomp = unicodedata.normalize("NFKD", text)
    plain = "".join(ch for ch in decomp if not unicodedata.combining(ch))
    return [w for w in re.split(r"[^A-Za-z0-9\u00C0-\uFFFF]+", plain) if w]


def _author_surname_key(author_name: str) -> str:
    """Extract lowercase NFKD family-name token across 'Family, Given', 'Family AB', and 'Given Family' forms."""
    raw = author_name.strip()
    if not raw:
        return ""
    if "," in raw:
        fam_words = [w.lower() for w in _norm_alpha_words(raw.split(",", 1)[0]) if w.lower() not in _AUTHOR_SUFFIX_NORM]
        return fam_words[-1] if fam_words else ""
    words = [w for w in _norm_alpha_words(raw) if w.lower() not in _AUTHOR_SUFFIX_NORM]
    if not words:
        return ""
    if len(words) >= 2 and len(words[-1]) <= 3 and words[-1].isupper():
        return words[-2].lower()
    return words[-1].lower()


def _author_lists_compatible(list_a: Sequence[str], list_b: Sequence[str]) -> bool:
    """Verify whether two non-empty author lists refer to compatible ordered author sequences."""
    m = min(len(list_a), len(list_b))
    if m == 0:
        return True
    s0_a = _author_surname_key(list_a[0])
    s0_b = _author_surname_key(list_b[0])
    if s0_a and s0_b and s0_a != s0_b:
        return False
    check_n = min(m, 10)
    matches = 0
    compared = 0
    for j in range(check_n):
        ka = _author_surname_key(list_a[j])
        kb = _author_surname_key(list_b[j])
        if not ka or not kb:
            continue
        compared += 1
        if ka == kb:
            matches += 1
    if compared == 0:
        return True
    if check_n <= 4:
        return matches == compared
    return (matches / compared) >= 0.8


def _merge_authors_and_truncation(keeper: Dict[str, object], incoming: Dict[str, object]) -> None:
    """Keep the more complete compatible author list together with its own truncation flag across orders."""
    k_list, k_tr, k_str = _extract_author_list_and_trunc(keeper)
    in_list, in_tr, in_str = _extract_author_list_and_trunc(incoming)

    if not k_list and not in_list:
        return
    if not k_list and in_list:
        keeper["authors"] = in_str
        keeper["authors_truncated"] = "True" if in_tr else ""
        return
    if k_list and not in_list:
        keeper["authors"] = k_str
        keeper["authors_truncated"] = "True" if k_tr else ""
        return

    adopt_incoming = False
    if _author_lists_compatible(k_list, in_list):
        if len(in_list) > len(k_list):
            adopt_incoming = True
    if adopt_incoming:
        keeper["authors"] = in_str
        keeper["authors_truncated"] = "True" if in_tr else ""
    else:
        keeper["authors"] = k_str
        same_len_either_trunc = (
            len(in_list) == len(k_list)
            and _author_lists_compatible(k_list, in_list)
            and (k_tr or in_tr)
        )
        keeper["authors_truncated"] = "True" if (k_tr or same_len_either_trunc) else ""


def _parse_roman(token: str) -> Optional[int]:
    """Convert a lowercase Roman numeral (1..3999) to an integer, or return None if invalid."""
    tok = token.strip().lower()
    if not tok or not _ROMAN_REGEX.fullmatch(tok):
        return None
    total = 0
    prev = 0
    for ch in reversed(tok):
        val = _ROMAN_VALS[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if total > 0 else None


def normalize_doi(raw_doi: Optional[str]) -> str:
    """Normalize a structured DOI string to lowercase bare 10.xxxx/... format without altering registered suffix punctuation."""
    if not raw_doi:
        return ""
    cleaned = str(raw_doi).strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.I)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.I).strip().lower()
    return cleaned if _VALID_DOI_RE.fullmatch(cleaned) else ""


def normalize_title(raw_title: Optional[str]) -> str:
    """Decode HTML entities/tags and strip combining diacritics via NFKD across all Unicode scripts."""
    if not raw_title:
        return ""
    plain = clean_upstream_text(raw_title)
    decomposed = unicodedata.normalize("NFKD", plain)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    tokens = [ch if ch.isalnum() else " " for ch in without_marks]
    return re.sub(r"\s+", " ", "".join(tokens)).strip()


def extract_eric_id(rec: Dict[str, object]) -> str:
    """Extract canonical IES ERIC accession identifier (ED/EJ + 6 to 8 digits) if present."""
    for key in ("eric_id", "id", "accession_number"):
        val = str(rec.get(key) or "").strip().upper()
        if _ERIC_ID_RE.fullmatch(val):
            return val
    return ""


def has_wrapper_prefix(norm_title_str: str) -> bool:
    """Detect whether a normalized title opens with a commentary/reply/correction/erratum wrapper token."""
    return bool(_WRAPPER_PREFIX_RE.search(norm_title_str))


def extract_structural_numerals(norm_title_str: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Extract canonicalized structural part designators and ordered non-year numeric tokens."""
    explicit_parts: List[str] = []

    def _replace_match(match: re.Match[str]) -> str:
        label, raw_num = match.group(1), match.group(2)
        canon_label = "volume" if label == "vol" else label
        if raw_num.isdigit():
            canon_num = str(int(raw_num))
        else:
            parsed = _parse_roman(raw_num)
            if parsed is None:
                return match.group(0)
            canon_num = str(parsed)
        explicit_parts.append(f"{canon_label}:{canon_num}")
        return f"{label} {canon_num}"

    canon_str = _STRUCTURAL_MARKER_RE.sub(_replace_match, norm_title_str)
    nums = [
        tok
        for tok in _NON_YEAR_DIGIT_RE.findall(canon_str)
        if not (len(tok) == 4 and tok.startswith(("19", "20")))
    ]
    return tuple(explicit_parts), tuple(nums)


def _titles_compatible_s3_s4(
    norm_a: str,
    wrap_a: bool,
    parts_a: Tuple[str, ...],
    nums_a: Tuple[str, ...],
    norm_b: str,
    wrap_b: bool,
    parts_b: Tuple[str, ...],
    nums_b: Tuple[str, ...],
) -> bool:
    """Enforce Safeguards S3 (wrapper-prefix symmetry) and S4 (structural/numeric designators)."""
    if not norm_a or not norm_b:
        if nums_a and nums_b and nums_a != nums_b:
            return False
        return True
    if wrap_a != wrap_b:
        return False
    if parts_a != parts_b:
        return False
    if nums_a and nums_b and nums_a != nums_b:
        return False
    return True


def _enrich_keeper(
    keeper: Dict[str, object],
    incoming: Dict[str, object],
    doi: str,
    eric_id: str,
    norm_t: str,
    year: Optional[int],
    is_wrap: bool,
    part_toks: Tuple[str, ...],
    num_toks: Tuple[str, ...],
    target_i: int,
    seen_dois: Dict[str, List[int]],
    seen_erics: Dict[str, List[int]],
    retained_title_info: List[Tuple[str, bool, Tuple[str, ...], Tuple[str, ...]]],
    seen_entries: List[Tuple[str, Optional[int], bool, Tuple[str, ...], Tuple[str, ...], int]],
    entry_pos_by_retained: Dict[int, int],
) -> None:
    """Backfill empty identifier, title, year, numeric constraints, and bibliographic fields on merge."""
    if doi and not normalize_doi(str(keeper.get("doi") or "")):
        keeper["doi"] = doi
        seen_dois.setdefault(doi, []).append(target_i)
    if eric_id and not extract_eric_id(keeper):
        keeper["eric_id"] = eric_id
        seen_erics.setdefault(eric_id, []).append(target_i)

    cur_nt, cur_wrap, cur_parts, cur_nums = retained_title_info[target_i]
    index_dirty = False

    if not str(keeper.get("title") or "").strip() and str(incoming.get("title") or "").strip():
        keeper["title"] = incoming["title"]
        eff_nums = cur_nums or num_toks
        cur_nt, cur_wrap, cur_parts, cur_nums = norm_t, is_wrap, part_toks, eff_nums
        retained_title_info[target_i] = (cur_nt, cur_wrap, cur_parts, cur_nums)
        index_dirty = True
    elif not cur_nums and num_toks:
        cur_nums = num_toks
        retained_title_info[target_i] = (cur_nt, cur_wrap, cur_parts, cur_nums)
        index_dirty = True

    if keeper.get("year") in (None, "") and incoming.get("year") not in (None, ""):
        keeper["year"] = incoming["year"]
        index_dirty = True

    if index_dirty and cur_nt:
        raw_ky = keeper.get("year")
        cur_yr = int(str(raw_ky)) if raw_ky is not None and str(raw_ky).strip().isdigit() else year
        if target_i in entry_pos_by_retained:
            pos = entry_pos_by_retained[target_i]
            prev_entry = seen_entries[pos]
            eff_yr = prev_entry[1] if prev_entry[1] is not None else cur_yr
            seen_entries[pos] = (cur_nt, eff_yr, cur_wrap, cur_parts, cur_nums, target_i)
        else:
            entry_pos_by_retained[target_i] = len(seen_entries)
            seen_entries.append((cur_nt, cur_yr, cur_wrap, cur_parts, cur_nums, target_i))

    _merge_authors_and_truncation(keeper, incoming)

    for field in ("abstract", "accession_number"):
        if not str(keeper.get(field) or "").strip() and str(incoming.get(field) or "").strip():
            keeper[field] = incoming[field]


def _exact_id_pair_compatible(
    u: int,
    v: int,
    parsed: List[Tuple[str, str, str, Optional[int], bool, Tuple[str, ...], Tuple[str, ...]]],
) -> bool:
    """Symmetric S1/S2/S3/S4 pairwise compatibility check inside an exact-identifier group."""
    u_doi, u_eric, u_nt, _, u_wrap, u_parts, u_nums = parsed[u]
    v_doi, v_eric, v_nt, _, v_wrap, v_parts, v_nums = parsed[v]
    if u_doi and v_doi and u_doi != v_doi:
        return False
    if u_eric and v_eric and u_eric != v_eric:
        return False
    return _titles_compatible_s3_s4(u_nt, u_wrap, u_parts, u_nums, v_nt, v_wrap, v_parts, v_nums)


def _partition_exact_id_clusters(
    id_groups: Dict[str, List[int]],
    parsed: List[Tuple[str, str, str, Optional[int], bool, Tuple[str, ...], Tuple[str, ...]]],
    exact_id_ambiguous: Dict[int, int],
) -> Tuple[List[List[int]], Dict[int, List[int]]]:
    """Order-invariantly partition exact-ID groups into S1-S4 cliques after isolating bridge vertices."""
    all_clusters: List[List[int]] = []
    cluster_by_member: Dict[int, List[int]] = {}

    for _, member_indices in id_groups.items():
        if len(member_indices) < 2:
            continue
        uniq_members = list(dict.fromkeys(member_indices))
        nbrs: Dict[int, List[int]] = {
            u: [v for v in uniq_members if v != u and _exact_id_pair_compatible(u, v, parsed)]
            for u in uniq_members
        }
        bridges: Set[int] = set()
        for u in uniq_members:
            nu = nbrs[u]
            if len(nu) < 2:
                continue
            is_clique = True
            for ia in range(len(nu)):
                for ib in range(ia + 1, len(nu)):
                    if not _exact_id_pair_compatible(nu[ia], nu[ib], parsed):
                        is_clique = False
                        break
                if not is_clique:
                    break
            if not is_clique:
                bridges.add(u)
                comp_cnt = 0
                seen_n: Set[int] = set()
                for start in nu:
                    if start in seen_n:
                        continue
                    comp_cnt += 1
                    stack = [start]
                    seen_n.add(start)
                    while stack:
                        cur = stack.pop()
                        for nxt in nu:
                            if nxt not in seen_n and _exact_id_pair_compatible(cur, nxt, parsed):
                                seen_n.add(nxt)
                                stack.append(nxt)
                exact_id_ambiguous[u] = max(exact_id_ambiguous.get(u, 0), max(2, comp_cnt))

        remaining = [u for u in uniq_members if u not in bridges]
        visited: Set[int] = set()
        for u in remaining:
            if u in visited:
                continue
            comp: List[int] = []
            stack = [u]
            visited.add(u)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in remaining:
                    if nxt not in visited and _exact_id_pair_compatible(cur, nxt, parsed):
                        visited.add(nxt)
                        stack.append(nxt)
            if len(comp) >= 2:
                comp.sort()
                all_clusters.append(comp)
                for m in comp:
                    if m not in exact_id_ambiguous:
                        cluster_by_member[m] = comp

    return all_clusters, cluster_by_member


def _peers_directly_compatible(
    a: int,
    b: int,
    parsed: List[Tuple[str, str, str, Optional[int], bool, Tuple[str, ...], Tuple[str, ...]]],
    fuzzy_threshold: float,
    max_year_gap: int,
) -> bool:
    """Return True when exact-DOI peer `a` and exact-ERIC peer `b` represent compatible records."""
    if a == b:
        return True
    a_doi, a_eric, a_nt, a_yr, a_wrap, a_parts, a_nums = parsed[a]
    b_doi, b_eric, b_nt, b_yr, b_wrap, b_parts, b_nums = parsed[b]
    if a_doi and b_doi and a_doi != b_doi:
        return False
    if a_eric and b_eric and a_eric != b_eric:
        return False
    if not _titles_compatible_s3_s4(a_nt, a_wrap, a_parts, a_nums, b_nt, b_wrap, b_parts, b_nums):
        return False
    if (a_doi and a_doi == b_doi) or (a_eric and a_eric == b_eric):
        return True
    if a_nt and b_nt:
        if a_yr is not None and b_yr is not None and abs(a_yr - b_yr) > max_year_gap:
            return False
        if a_nt == b_nt:
            return True
        if difflib.SequenceMatcher(None, a_nt, b_nt).ratio() >= fuzzy_threshold:
            return True
        return False
    return True


def _propagate_unambiguous_exact_id_attributes(
    clusters: Sequence[Sequence[int]],
    records: Sequence[Dict[str, object]],
    parsed: List[Tuple[str, str, str, Optional[int], bool, Tuple[str, ...], Tuple[str, ...]]],
    fuzzy_threshold: float,
    max_year_gap: int,
    exact_id_ambiguous: Dict[int, int],
    inferred_year: Dict[int, int],
    inferred_nums: Dict[int, Tuple[str, ...]],
    inferred_doi: Dict[int, str],
    inferred_eric: Dict[int, str],
    inferred_title: Dict[int, Tuple[str, str, bool, Tuple[str, ...]]],
) -> bool:
    """Propagate year, title, numerals, and partner identifier within verified unambiguous exact-ID clusters."""
    progressed = False
    for raw_cl in clusters:
        cl = [m for m in raw_cl if m not in exact_id_ambiguous]
        if len(cl) < 2:
            continue

        def _eff_t_tuple(m: int) -> Tuple[str, str, bool, Tuple[str, ...]]:
            if parsed[m][2]:
                return (parsed[m][2], str(records[m].get("title") or "").strip(), parsed[m][4], parsed[m][5])
            return inferred_title.get(m, ("", "", False, ()))

        titled_m = [m for m in cl if _eff_t_tuple(m)[0]]
        untitled_m = [m for m in cl if not _eff_t_tuple(m)[0]]
        if titled_m and untitled_m:
            distinct_nts = sorted({_eff_t_tuple(m)[0] for m in titled_m})
            titles_consistent = True
            if len(distinct_nts) > 1:
                for ia in range(len(distinct_nts)):
                    for ib in range(ia + 1, len(distinct_nts)):
                        if difflib.SequenceMatcher(None, distinct_nts[ia], distinct_nts[ib]).ratio() < fuzzy_threshold:
                            titles_consistent = False
                            break
                    if not titles_consistent:
                        break
            if not titles_consistent:
                for u in untitled_m:
                    exact_id_ambiguous[u] = max(exact_id_ambiguous.get(u, 0), len(distinct_nts))
                    inferred_title.pop(u, None)
                    progressed = True
                cl = [m for m in cl if m not in exact_id_ambiguous]
                if len(cl) < 2:
                    continue
            else:
                rep_t = max(
                    (_eff_t_tuple(m) for m in titled_m),
                    key=lambda tt: (len(tt[0]), tt[0], tt[1]),
                )
                for u in untitled_m:
                    inferred_title[u] = rep_t
                    progressed = True
        elif len(titled_m) >= 2:
            # Verify any newly inferred title on formerly untitled members still agrees across clusters
            distinct_nts = sorted({_eff_t_tuple(m)[0] for m in titled_m})
            if len(distinct_nts) > 1:
                ok_all = True
                for ia in range(len(distinct_nts)):
                    for ib in range(ia + 1, len(distinct_nts)):
                        if difflib.SequenceMatcher(None, distinct_nts[ia], distinct_nts[ib]).ratio() < fuzzy_threshold:
                            ok_all = False
                            break
                    if not ok_all:
                        break
                if not ok_all:
                    for m in cl:
                        if not parsed[m][2]:
                            exact_id_ambiguous[m] = max(exact_id_ambiguous.get(m, 0), len(distinct_nts))
                            inferred_title.pop(m, None)
                            progressed = True

        cl = [m for m in cl if m not in exact_id_ambiguous]
        if len(cl) < 2:
            continue

        dated_years = [
            parsed[m][3] if parsed[m][3] is not None else inferred_year.get(m)
            for m in cl
            if (parsed[m][3] is not None or m in inferred_year)
        ]
        if dated_years and (max(dated_years) - min(dated_years) <= max_year_gap):  # type: ignore[type-var]
            canon_yr = min(dated_years)  # type: ignore[type-var]
            assert canon_yr is not None
            for m in cl:
                if parsed[m][3] is None and m not in inferred_year:
                    inferred_year[m] = canon_yr
                    progressed = True

        cl_nums_set = {parsed[m][6] or inferred_nums.get(m, ()) for m in cl if (parsed[m][6] or m in inferred_nums)}
        if len(cl_nums_set) == 1:
            c_nums = next(iter(cl_nums_set))
            for m in cl:
                if not parsed[m][6]:
                    if m in inferred_nums and inferred_nums[m] != c_nums:
                        exact_id_ambiguous[m] = 2
                        inferred_nums.pop(m, None)
                        progressed = True
                    elif m not in inferred_nums:
                        inferred_nums[m] = c_nums
                        progressed = True

        cl_dois = {parsed[m][0] or inferred_doi.get(m, "") for m in cl if (parsed[m][0] or m in inferred_doi)}
        if len(cl_dois) == 1:
            c_doi = next(iter(cl_dois))
            for m in cl:
                if not parsed[m][0]:
                    if m in inferred_doi and inferred_doi[m] != c_doi:
                        exact_id_ambiguous[m] = 2
                        inferred_doi.pop(m, None)
                        progressed = True
                    elif m not in inferred_doi:
                        inferred_doi[m] = c_doi
                        progressed = True

        cl_erics = {parsed[m][1] or inferred_eric.get(m, "") for m in cl if (parsed[m][1] or m in inferred_eric)}
        if len(cl_erics) == 1:
            c_eric = next(iter(cl_erics))
            for m in cl:
                if not parsed[m][1]:
                    if m in inferred_eric and inferred_eric[m] != c_eric:
                        exact_id_ambiguous[m] = 2
                        inferred_eric.pop(m, None)
                        progressed = True
                    elif m not in inferred_eric:
                        inferred_eric[m] = c_eric
                        progressed = True
        elif len(cl_erics) >= 2:
            for m in cl:
                if not parsed[m][1] and m in inferred_eric:
                    exact_id_ambiguous[m] = max(exact_id_ambiguous.get(m, 0), len(cl_erics))
                    inferred_eric.pop(m, None)
                    progressed = True

    return progressed


def deduplicate_records(
    records: List[Dict[str, object]],
    fuzzy_threshold: float = 0.92,
    max_year_gap: int = 1,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Deduplicate multi-source bibliographic records while enforcing four rule guards (S1-S4)."""
    if not (0.50 <= fuzzy_threshold <= 1.0):
        raise ValueError("fuzzy_threshold must lie in [0.50, 1.00].")

    parsed: List[
        Tuple[str, str, str, Optional[int], bool, Tuple[str, ...], Tuple[str, ...]]
    ] = []
    by_doi_group: Dict[str, List[int]] = {}
    by_eric_group: Dict[str, List[int]] = {}

    for idx, rec in enumerate(records):
        doi = normalize_doi(str(rec.get("doi") or ""))
        eric_id = extract_eric_id(rec)
        norm_t = normalize_title(str(rec.get("title") or ""))
        raw_y = rec.get("year")
        year = int(str(raw_y)) if raw_y is not None and str(raw_y).strip().isdigit() else None
        is_wrap = has_wrapper_prefix(norm_t)
        part_toks, num_toks = extract_structural_numerals(norm_t)
        parsed.append((doi, eric_id, norm_t, year, is_wrap, part_toks, num_toks))
        if doi:
            by_doi_group.setdefault(doi, []).append(idx)
        if eric_id:
            by_eric_group.setdefault(eric_id, []).append(idx)

    exact_id_ambiguous: Dict[int, int] = {}
    inferred_year: Dict[int, int] = {}
    inferred_nums: Dict[int, Tuple[str, ...]] = {}
    inferred_doi: Dict[int, str] = {}
    inferred_eric: Dict[int, str] = {}
    inferred_title: Dict[int, Tuple[str, str, bool, Tuple[str, ...]]] = {}

    doi_clusters, doi_cl_of = _partition_exact_id_clusters(by_doi_group, parsed, exact_id_ambiguous)
    eric_clusters, eric_cl_of = _partition_exact_id_clusters(by_eric_group, parsed, exact_id_ambiguous)

    # Cross-identifier (DOI + ERIC) bridge check: if record x links DOI peers and ERIC peers that
    # conflict under S1/S2/S3/S4 or represent incompatible distinct titles, keep x separate across all orders.
    for x in set(doi_cl_of).intersection(eric_cl_of):
        if x in exact_id_ambiguous:
            continue
        doi_peers = [m for m in doi_cl_of[x] if m != x and m not in exact_id_ambiguous]
        eric_peers = [m for m in eric_cl_of[x] if m != x and m not in exact_id_ambiguous]
        if any(
            not _peers_directly_compatible(a, b, parsed, fuzzy_threshold, max_year_gap)
            for a in doi_peers
            for b in eric_peers
        ):
            exact_id_ambiguous[x] = max(exact_id_ambiguous.get(x, 0), 2)

    for _ in range(4):
        p1 = _propagate_unambiguous_exact_id_attributes(
            doi_clusters, records, parsed, fuzzy_threshold, max_year_gap,
            exact_id_ambiguous, inferred_year, inferred_nums, inferred_doi, inferred_eric, inferred_title,
        )
        p2 = _propagate_unambiguous_exact_id_attributes(
            eric_clusters, records, parsed, fuzzy_threshold, max_year_gap,
            exact_id_ambiguous, inferred_year, inferred_nums, inferred_doi, inferred_eric, inferred_title,
        )
        if not (p1 or p2):
            break

    id_by_title: Dict[str, List[int]] = {}
    id_by_year: Dict[int, List[int]] = {}
    num_by_year: Dict[int, List[int]] = {}
    for idx, (doi, eric_id, norm_t, year, _, _, num_toks) in enumerate(parsed):
        eff_nt = norm_t or (inferred_title[idx][0] if idx in inferred_title else "")
        eff_y = year if year is not None else inferred_year.get(idx)
        eff_doi = doi or inferred_doi.get(idx, "")
        eff_eric = eric_id or inferred_eric.get(idx, "")
        eff_nums = num_toks or inferred_nums.get(idx, ())
        if eff_nt and eff_y is not None and idx not in exact_id_ambiguous:
            if eff_doi or eff_eric:
                id_by_title.setdefault(eff_nt, []).append(idx)
                id_by_year.setdefault(eff_y, []).append(idx)
            if eff_nums:
                num_by_year.setdefault(eff_y, []).append(idx)

    locked_doi: Dict[int, str] = {}
    locked_eric: Dict[int, str] = {}
    title_ambiguous: Dict[int, int] = {}
    fuzzy_num_ambiguous: Dict[int, int] = {}

    # Pass 1 of title-year pre-pass: Tier-1 O(1) exact-title identifier locking & conflict check
    for idx, (doi, eric_id, norm_t, year, is_wrap, part_toks, num_toks) in enumerate(parsed):
        eff_nt = norm_t or (inferred_title[idx][0] if idx in inferred_title else "")
        eff_y = year if year is not None else inferred_year.get(idx)
        if idx in exact_id_ambiguous or not eff_nt or eff_y is None:
            continue
        eff_wrap = is_wrap if norm_t else (inferred_title[idx][2] if idx in inferred_title else False)
        eff_parts = part_toks if norm_t else (inferred_title[idx][3] if idx in inferred_title else ())
        eff_doi = doi or inferred_doi.get(idx, "")
        eff_eric = eric_id or inferred_eric.get(idx, "")
        eff_nums = num_toks or inferred_nums.get(idx, ())
        if eff_doi and eff_eric:
            continue

        t1_dois: Set[str] = set()
        t1_erics: Set[str] = set()
        for k in id_by_title.get(eff_nt, ()):
            if k == idx or k in exact_id_ambiguous:
                continue
            k_doi_raw, k_eric_raw, k_nt_raw, k_yr_raw, k_wrap_raw, k_parts_raw, k_nums_raw = parsed[k]
            k_nt = k_nt_raw or (inferred_title[k][0] if k in inferred_title else "")
            k_wrap = k_wrap_raw if k_nt_raw else (inferred_title[k][2] if k in inferred_title else False)
            k_parts = k_parts_raw if k_nt_raw else (inferred_title[k][3] if k in inferred_title else ())
            k_yr = k_yr_raw if k_yr_raw is not None else inferred_year.get(k)
            if k_yr is None or abs(eff_y - k_yr) > max_year_gap:
                continue
            k_doi = k_doi_raw or inferred_doi.get(k, "")
            k_eric = k_eric_raw or inferred_eric.get(k, "")
            k_nums = k_nums_raw or inferred_nums.get(k, ())
            if eff_doi and k_doi and eff_doi != k_doi:
                continue
            if eff_eric and k_eric and eff_eric != k_eric:
                continue
            if not _titles_compatible_s3_s4(eff_nt, eff_wrap, eff_parts, eff_nums, k_nt, k_wrap, k_parts, k_nums):
                continue
            if k_doi:
                t1_dois.add(k_doi)
            if k_eric:
                t1_erics.add(k_eric)

        if (not eff_doi and len(t1_dois) >= 2) or (not eff_eric and len(t1_erics) >= 2):
            title_ambiguous[idx] = max(
                len(t1_dois) if not eff_doi else 0,
                len(t1_erics) if not eff_eric else 0,
            )
            continue
        if not eff_doi and len(t1_dois) == 1:
            locked_doi[idx] = next(iter(t1_dois))
        if not eff_eric and len(t1_erics) == 1:
            locked_eric[idx] = next(iter(t1_erics))

    # Pass 2 of title-year pre-pass:
    #   (a) Numeral-free base-title check across ALL S1/S2/S3/S4-compatible numbered neighbors
    #   (b) Tier-2 fuzzy conflicting-identifier check for records without an identifier
    for idx, (doi, eric_id, norm_t, year, is_wrap, part_toks, num_toks) in enumerate(parsed):
        eff_nt = norm_t or (inferred_title[idx][0] if idx in inferred_title else "")
        eff_y = year if year is not None else inferred_year.get(idx)
        if idx in exact_id_ambiguous or idx in title_ambiguous or not eff_nt or eff_y is None:
            continue
        eff_wrap = is_wrap if norm_t else (inferred_title[idx][2] if idx in inferred_title else False)
        eff_parts = part_toks if norm_t else (inferred_title[idx][3] if idx in inferred_title else ())
        my_doi = doi or inferred_doi.get(idx, "") or locked_doi.get(idx, "")
        my_eric = eric_id or inferred_eric.get(idx, "") or locked_eric.get(idx, "")
        eff_nums = num_toks or inferred_nums.get(idx, ())
        len_nt = len(eff_nt)

        if not eff_nums:
            distinct_nums: Set[Tuple[str, ...]] = set()
            for yr_bucket in range(eff_y - max_year_gap, eff_y + max_year_gap + 1):
                for k in num_by_year.get(yr_bucket, ()):
                    if k == idx or k in exact_id_ambiguous:
                        continue
                    k_doi_raw, k_eric_raw, k_nt_raw, _, k_wrap_raw, k_parts_raw, k_nums_raw = parsed[k]
                    k_nt = k_nt_raw or (inferred_title[k][0] if k in inferred_title else "")
                    k_wrap = k_wrap_raw if k_nt_raw else (inferred_title[k][2] if k in inferred_title else False)
                    k_parts = k_parts_raw if k_nt_raw else (inferred_title[k][3] if k in inferred_title else ())
                    k_doi = k_doi_raw or inferred_doi.get(k, "") or locked_doi.get(k, "")
                    k_eric = k_eric_raw or inferred_eric.get(k, "") or locked_eric.get(k, "")
                    k_nums = k_nums_raw or inferred_nums.get(k, ())
                    if my_doi and k_doi and my_doi != k_doi:
                        continue
                    if my_eric and k_eric and my_eric != k_eric:
                        continue
                    if eff_wrap != k_wrap or eff_parts != k_parts:
                        continue
                    len_k = len(k_nt)
                    if 2.0 * min(len_nt, len_k) < fuzzy_threshold * (len_nt + len_k):
                        continue
                    if difflib.SequenceMatcher(None, eff_nt, k_nt).ratio() >= fuzzy_threshold:
                        distinct_nums.add(k_nums)
            if len(distinct_nums) >= 2:
                fuzzy_num_ambiguous[idx] = len(distinct_nums)

        if my_doi or my_eric or idx in fuzzy_num_ambiguous:
            continue

        t2_dois: Set[str] = set()
        t2_erics: Set[str] = set()
        for yr_bucket in range(eff_y - max_year_gap, eff_y + max_year_gap + 1):
            for k in id_by_year.get(yr_bucket, ()):
                if k == idx or k in exact_id_ambiguous:
                    continue
                k_doi_raw, k_eric_raw, k_nt_raw, _, k_wrap_raw, k_parts_raw, k_nums_raw = parsed[k]
                k_nt = k_nt_raw or (inferred_title[k][0] if k in inferred_title else "")
                k_wrap = k_wrap_raw if k_nt_raw else (inferred_title[k][2] if k in inferred_title else False)
                k_parts = k_parts_raw if k_nt_raw else (inferred_title[k][3] if k in inferred_title else ())
                k_doi = k_doi_raw or inferred_doi.get(k, "")
                k_eric = k_eric_raw or inferred_eric.get(k, "")
                k_nums = k_nums_raw or inferred_nums.get(k, ())
                if not _titles_compatible_s3_s4(eff_nt, eff_wrap, eff_parts, eff_nums, k_nt, k_wrap, k_parts, k_nums):
                    continue
                len_k = len(k_nt)
                if 2.0 * min(len_nt, len_k) < fuzzy_threshold * (len_nt + len_k):
                    continue
                if difflib.SequenceMatcher(None, eff_nt, k_nt).ratio() >= fuzzy_threshold:
                    if k_doi:
                        t2_dois.add(k_doi)
                    if k_eric:
                        t2_erics.add(k_eric)

        if len(t2_dois) >= 2 or len(t2_erics) >= 2:
            title_ambiguous[idx] = max(len(t2_dois), len(t2_erics))

    retained: List[Dict[str, object]] = []
    dup_log: List[Dict[str, object]] = []
    seen_dois: Dict[str, List[int]] = {}
    seen_erics: Dict[str, List[int]] = {}
    retained_exact_ambiguous: Set[int] = set()
    retained_title_ambiguous: Set[int] = set()
    retained_fuzzy_num_ambiguous: Set[int] = set()
    retained_locked_doi: Dict[int, str] = {}
    retained_locked_eric: Dict[int, str] = {}
    seen_entries: List[
        Tuple[str, Optional[int], bool, Tuple[str, ...], Tuple[str, ...], int]
    ] = []
    entry_pos_by_retained: Dict[int, int] = {}
    retained_title_info: List[Tuple[str, bool, Tuple[str, ...], Tuple[str, ...]]] = []

    for idx, rec in enumerate(records):
        doi, eric_id, norm_t, year, is_wrap, part_toks, num_toks = parsed[idx]
        is_exact_ambig = idx in exact_id_ambiguous
        has_inf_title = (not norm_t) and (not is_exact_ambig) and (idx in inferred_title)
        eff_nt = inferred_title[idx][0] if has_inf_title else norm_t
        eff_raw_title = inferred_title[idx][1] if has_inf_title else str(rec.get("title") or "")
        eff_wrap = inferred_title[idx][2] if has_inf_title else is_wrap
        eff_parts = inferred_title[idx][3] if has_inf_title else part_toks
        eff_year = year if (year is not None or is_exact_ambig) else inferred_year.get(idx)
        eff_nums = num_toks or (inferred_nums.get(idx, ()) if not is_exact_ambig else ())
        eff_exact_doi = doi or (inferred_doi.get(idx, "") if not is_exact_ambig else "")
        eff_exact_eric = eric_id or (inferred_eric.get(idx, "") if not is_exact_ambig else "")
        eff_doi_hint = (eff_exact_doi or locked_doi.get(idx, "")) if not is_exact_ambig else ""
        eff_eric_hint = (eff_exact_eric or locked_eric.get(idx, "")) if not is_exact_ambig else ""

        eff_incoming = rec
        if (has_inf_title and eff_raw_title) or (rec.get("year") in (None, "") and eff_year is not None):
            eff_incoming = dict(rec)
            if has_inf_title and eff_raw_title:
                eff_incoming["title"] = eff_raw_title
            if eff_incoming.get("year") in (None, "") and eff_year is not None:
                eff_incoming["year"] = eff_year

        # 1. Exact DOI match (enforcing S2, S3, S4, and exact-ID bridge guard)
        if eff_exact_doi and eff_exact_doi in seen_dois and not is_exact_ambig:
            compatible_doi_targets = []
            for cand_i in seen_dois[eff_exact_doi]:
                if cand_i in retained_exact_ambiguous:
                    continue
                cand_eric = extract_eric_id(retained[cand_i]) or retained_locked_eric.get(cand_i, "")
                my_eric_check = eric_id or eff_eric_hint
                if my_eric_check and cand_eric and my_eric_check != cand_eric:
                    continue
                c_nt, c_wrap, c_parts, c_nums = retained_title_info[cand_i]
                if not _titles_compatible_s3_s4(eff_nt, eff_wrap, eff_parts, eff_nums, c_nt, c_wrap, c_parts, c_nums):
                    continue
                compatible_doi_targets.append(cand_i)
            if len(compatible_doi_targets) == 1:
                target_i = compatible_doi_targets[0]
                keeper = retained[target_i]
                _enrich_keeper(
                    keeper, eff_incoming, eff_exact_doi, eff_exact_eric, eff_nt, eff_year, eff_wrap, eff_parts, eff_nums,
                    target_i, seen_dois, seen_erics, retained_title_info, seen_entries, entry_pos_by_retained,
                )
                if idx in fuzzy_num_ambiguous:
                    retained_fuzzy_num_ambiguous.add(target_i)
                    keeper["ambiguous_candidates_skipped"] = max(
                        int(keeper.get("ambiguous_candidates_skipped") or 0), fuzzy_num_ambiguous[idx]
                    )
                dup_log.append({
                    "input_index": idx,
                    "matched_retained_index": target_i,
                    "input_source": str(rec.get("source") or ""),
                    "matched_retained_source": str(keeper.get("source") or ""),
                    "cross_source": str(rec.get("source") or "") != str(keeper.get("source") or ""),
                    "reason": "EXACT_DOI",
                    "doi": doi,
                    "eric_id": eric_id,
                    "title": rec.get("title", ""),
                })
                continue

        # 2. Exact IES ERIC accession match (enforcing S1, S3, S4, and exact-ID bridge guard)
        if eff_exact_eric and eff_exact_eric in seen_erics and not is_exact_ambig:
            compatible_eric_targets = []
            for cand_i in seen_erics[eff_exact_eric]:
                if cand_i in retained_exact_ambiguous:
                    continue
                cand_doi = normalize_doi(str(retained[cand_i].get("doi") or "")) or retained_locked_doi.get(cand_i, "")
                my_doi_check = doi or eff_doi_hint
                if my_doi_check and cand_doi and my_doi_check != cand_doi:
                    continue
                c_nt, c_wrap, c_parts, c_nums = retained_title_info[cand_i]
                if not _titles_compatible_s3_s4(eff_nt, eff_wrap, eff_parts, eff_nums, c_nt, c_wrap, c_parts, c_nums):
                    continue
                compatible_eric_targets.append(cand_i)
            if len(compatible_eric_targets) == 1:
                target_i = compatible_eric_targets[0]
                keeper = retained[target_i]
                _enrich_keeper(
                    keeper, eff_incoming, eff_exact_doi, eff_exact_eric, eff_nt, eff_year, eff_wrap, eff_parts, eff_nums,
                    target_i, seen_dois, seen_erics, retained_title_info, seen_entries, entry_pos_by_retained,
                )
                if idx in fuzzy_num_ambiguous:
                    retained_fuzzy_num_ambiguous.add(target_i)
                    keeper["ambiguous_candidates_skipped"] = max(
                        int(keeper.get("ambiguous_candidates_skipped") or 0), fuzzy_num_ambiguous[idx]
                    )
                dup_log.append({
                    "input_index": idx,
                    "matched_retained_index": target_i,
                    "input_source": str(rec.get("source") or ""),
                    "matched_retained_source": str(keeper.get("source") or ""),
                    "cross_source": str(rec.get("source") or "") != str(keeper.get("source") or ""),
                    "reason": "EXACT_ERIC_ID",
                    "doi": doi,
                    "eric_id": eric_id,
                    "title": rec.get("title", ""),
                })
                continue

        # 3. Guarded title-year match (requires valid years within max_year_gap and non-ambiguous status)
        candidate_matches: List[Tuple[int, str, float]] = []
        if eff_nt and eff_year is not None and not is_exact_ambig and idx not in title_ambiguous:
            len_nt = len(eff_nt)
            my_eff_doi = doi or eff_doi_hint
            my_eff_eric = eric_id or eff_eric_hint
            is_my_fuzzy_num_ambig = idx in fuzzy_num_ambiguous

            for prev_t, prev_y, prev_wrap, prev_parts, prev_nums, ret_i in seen_entries:
                if ret_i in retained_exact_ambiguous or ret_i in retained_title_ambiguous:
                    continue
                if prev_y is None or abs(eff_year - prev_y) > max_year_gap:
                    continue
                keeper_candidate = retained[ret_i]
                prev_doi = normalize_doi(str(keeper_candidate.get("doi") or ""))
                prev_eric = extract_eric_id(keeper_candidate)
                eff_prev_doi = prev_doi or retained_locked_doi.get(ret_i, "")
                eff_prev_eric = prev_eric or retained_locked_eric.get(ret_i, "")

                if my_eff_doi and eff_prev_doi and my_eff_doi != eff_prev_doi:
                    continue
                if my_eff_eric and eff_prev_eric and my_eff_eric != eff_prev_eric:
                    continue

                c_nt, c_wrap, c_parts, c_nums = retained_title_info[ret_i]
                if not _titles_compatible_s3_s4(
                    eff_nt, eff_wrap, eff_parts, eff_nums, c_nt or prev_t, c_wrap, c_parts, c_nums
                ):
                    continue

                if eff_nt == prev_t:
                    candidate_matches.append((ret_i, "EXACT_NORMALIZED_TITLE_YEAR", 1.0))
                else:
                    if is_my_fuzzy_num_ambig or (ret_i in retained_fuzzy_num_ambiguous and eff_nums):
                        continue
                    len_prev = len(prev_t)
                    if 2.0 * min(len_nt, len_prev) < fuzzy_threshold * (len_nt + len_prev):
                        continue
                    ratio = difflib.SequenceMatcher(None, eff_nt, prev_t).ratio()
                    if ratio >= fuzzy_threshold:
                        candidate_matches.append((ret_i, f"FUZZY_TITLE_YEAR({ratio:.4f})", ratio))

        if len(candidate_matches) > 1:
            exact_tier = [m for m in candidate_matches if m[1] == "EXACT_NORMALIZED_TITLE_YEAR"]
            if exact_tier:
                candidate_matches = exact_tier

        if len(candidate_matches) == 1:
            matched_ret_idx, match_reason, _ = candidate_matches[0]
            keeper = retained[matched_ret_idx]
            _enrich_keeper(
                keeper, eff_incoming, doi, eric_id, eff_nt, eff_year, eff_wrap, eff_parts, eff_nums,
                matched_ret_idx, seen_dois, seen_erics, retained_title_info, seen_entries, entry_pos_by_retained,
            )
            if idx in fuzzy_num_ambiguous:
                retained_fuzzy_num_ambiguous.add(matched_ret_idx)
                keeper["ambiguous_candidates_skipped"] = max(
                    int(keeper.get("ambiguous_candidates_skipped") or 0), fuzzy_num_ambiguous[idx]
                )
            dup_log.append({
                "input_index": idx,
                "matched_retained_index": matched_ret_idx,
                "input_source": str(rec.get("source") or ""),
                "matched_retained_source": str(keeper.get("source") or ""),
                "cross_source": str(rec.get("source") or "") != str(keeper.get("source") or ""),
                "reason": match_reason,
                "doi": doi,
                "eric_id": eric_id,
                "title": rec.get("title", ""),
            })
            continue

        new_ret_idx = len(retained)
        enriched = dict(eff_incoming)
        enriched["doi"] = eff_exact_doi
        if eff_exact_eric:
            enriched["eric_id"] = eff_exact_eric
        else:
            enriched.setdefault("eric_id", "")

        r_aus, r_tr, r_au_str = _extract_author_list_and_trunc(enriched)
        if r_aus:
            enriched["authors"] = r_au_str
        if r_tr:
            enriched["authors_truncated"] = "True"
        elif "authors_truncated" in enriched:
            enriched["authors_truncated"] = ""

        pre_ambig = max(
            exact_id_ambiguous.get(idx, 0),
            title_ambiguous.get(idx, 0),
            fuzzy_num_ambiguous.get(idx, 0),
        )
        ambig_total = max(pre_ambig, len(candidate_matches) if len(candidate_matches) > 1 else 0)
        if ambig_total > 1:
            enriched["ambiguous_candidates_skipped"] = ambig_total
        if idx in exact_id_ambiguous:
            retained_exact_ambiguous.add(new_ret_idx)
        if idx in title_ambiguous or len(candidate_matches) > 1:
            retained_title_ambiguous.add(new_ret_idx)
        if idx in fuzzy_num_ambiguous:
            retained_fuzzy_num_ambiguous.add(new_ret_idx)
        if eff_doi_hint and not doi:
            retained_locked_doi[new_ret_idx] = eff_doi_hint
        if eff_eric_hint and not eric_id:
            retained_locked_eric[new_ret_idx] = eff_eric_hint

        retained.append(enriched)
        retained_title_info.append((eff_nt, eff_wrap, eff_parts, eff_nums))
        if eff_exact_doi:
            seen_dois.setdefault(eff_exact_doi, []).append(new_ret_idx)
        if eff_exact_eric:
            seen_erics.setdefault(eff_exact_eric, []).append(new_ret_idx)
        if eff_nt:
            entry_pos_by_retained[new_ret_idx] = len(seen_entries)
            seen_entries.append((eff_nt, eff_year, eff_wrap, eff_parts, eff_nums, new_ret_idx))

    return retained, dup_log


def naive_fuzzy_deduplicate(
    records: List[Dict[str, object]],
    fuzzy_threshold: float = 0.90,
    max_year_gap: int = 1,
) -> List[Dict[str, object]]:
    """Baseline unguarded threshold-only fuzzy title-year deduplicator (exact DOI collapse + fuzzy title-year)."""
    retained: List[Dict[str, object]] = []
    seen_dois: Set[str] = set()
    seen_titles: List[Tuple[str, Optional[int], str]] = []
    for rec in records:
        doi = normalize_doi(str(rec.get("doi") or ""))
        if doi and doi in seen_dois:
            continue
        norm_t = normalize_title(str(rec.get("title") or ""))
        raw_y = rec.get("year")
        year = int(str(raw_y)) if raw_y is not None and str(raw_y).strip().isdigit() else None
        is_dup = False
        if norm_t:
            for prev_t, prev_y, _ in seen_titles:
                if year is not None and prev_y is not None and abs(year - prev_y) > max_year_gap:
                    continue
                if norm_t == prev_t or difflib.SequenceMatcher(None, norm_t, prev_t).ratio() >= fuzzy_threshold:
                    is_dup = True
                    break
        if is_dup:
            continue
        if doi:
            seen_dois.add(doi)
        if norm_t:
            seen_titles.append((norm_t, year, doi))
        retained.append(dict(rec))
    return retained
