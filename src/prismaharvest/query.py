"""Structured Boolean search specification and API-native syntax translators."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Sequence


@dataclass
class SearchSpec:
    """Declarative specification for a PRISMA-S multi-database search."""
    review_title: str
    concept_blocks: Dict[str, List[str]]
    year_start: int = 2000
    year_end: int = 2026
    databases: List[str] = field(
        default_factory=lambda: [
            "openalex", "crossref", "europe_pmc", "semantic_scholar", "eric", "arxiv"
        ]
    )
    crossref_subqueries: List[str] = field(default_factory=list)
    seed_dois: List[Dict[str, str]] = field(default_factory=list)
    forward_snowball_filter: str = ""
    fuzzy_threshold: float = 0.92
    max_pages_per_api: int = 5
    max_forward_snowball_pages: int = 5
    polite_mailto: str = ""

    @classmethod
    def from_json(cls, path: str | Path) -> "SearchSpec":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def to_json(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(self.__dict__, indent=2, ensure_ascii=False) + "\n")


def build_canonical_boolean(concept_blocks: Dict[str, Sequence[str]]) -> str:
    """Build standard parenthesized AND-of-ORs quoted Boolean query string."""
    if not concept_blocks:
        raise ValueError("concept_blocks must contain at least one concept block.")
    clauses: List[str] = []
    for name, terms in concept_blocks.items():
        clean = [str(t).strip() for t in terms if str(t).strip()]
        if not clean:
            raise ValueError(f"Concept block '{name}' contains no non-empty terms.")
        or_clause = " OR ".join(f'"{t}"' for t in clean)
        clauses.append(f"({or_clause})")
    return " AND ".join(clauses)


def build_s2_bulk_query(concept_blocks: Dict[str, Sequence[str]]) -> str:
    """Translate concept blocks to Semantic Scholar Bulk Graph (+ / |) syntax."""
    clauses: List[str] = []
    for _, terms in concept_blocks.items():
        clean = [str(t).strip() for t in terms if str(t).strip()]
        clauses.append("(" + " | ".join(f'"{t}"' for t in clean) + ")")
    return " + ".join(clauses)


def build_arxiv_query(concept_blocks: Dict[str, Sequence[str]]) -> str:
    """Translate concept blocks to arXiv Atom API all:"term" Boolean syntax."""
    clauses: List[str] = []
    for _, terms in concept_blocks.items():
        clean = [str(t).strip() for t in terms if str(t).strip()]
        clauses.append("(" + " OR ".join(f'all:"{t}"' for t in clean) + ")")
    return " AND ".join(clauses)


def build_default_crossref_subqueries(concept_blocks: Dict[str, Sequence[str]], cap: int = 8) -> List[str]:
    """Generate top-ranked Crossref bibliographic phrase queries when not explicitly listed."""
    blocks = [list(v) for v in concept_blocks.values() if v]
    if not blocks:
        return []
    if len(blocks) == 1:
        return [f'"{t}"' for t in blocks[0][:cap]]
    primary = blocks[0]
    others = [" ".join(b[:2]) for b in blocks[1:]]
    suffix = " ".join(others)
    return [f'"{p}" {suffix}'.strip() for p in primary[:cap]]
