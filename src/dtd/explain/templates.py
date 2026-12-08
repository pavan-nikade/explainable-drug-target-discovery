"""Plain-English explanations built from computed evidence, with guardrails.

Every sentence is produced from a template and filled only with names and numbers
the code computed. The optional language-model rewrite (added later) must pass
check_names() and check_numbers() before its output is shown.
"""

from __future__ import annotations

import re

from dtd.evidence.paths import Path_

DISCLAIMER = (
    "This is a computational hypothesis from curated associations in CTD. "
    "It is not evidence that the drug treats the disease."
)


def explain(drug: str, disease: str, score: float, paths: list[Path_],
            pathway_size: dict[str, int] | None = None, top_k: int = 3) -> str:
    """Plain-English explanation. Shared pathways are ranked by specificity (fewest genes)
    so the reader sees the informative links first, not broad pathways like 'Metabolic pathways'."""
    direct = [p for p in paths if p.kind == "direct"]
    indirect = [p for p in paths if p.kind == "indirect"]
    if not paths:
        return (f"The model scored {drug} against {disease} at {score:.3f}, but no gene or "
                f"pathway connects them in the data, so no evidence path can be shown. "
                f"{DISCLAIMER}")

    parts = [f"The model scored {drug} against {disease} at {score:.3f}."]
    if direct:
        genes = _unique([p.names[1] for p in direct])
        parts.append(f"{disease} is directly linked to {_join(genes, limit=5)}, which CTD also links to {drug}.")
    if indirect:
        genes = _unique([p.names[1] for p in indirect])
        name_of = {p.ids[2]: p.names[2] for p in indirect}
        pw_ids = list(name_of)
        if pathway_size:
            pw_ids.sort(key=lambda i: (pathway_size.get(i, 10**9), name_of[i]))
        top = [name_of[i] for i in pw_ids[:top_k]]
        more = len(pw_ids) - len(top)
        sentence = (f"{drug} is linked to {_join(genes, limit=5)}, and these genes share "
                    f"{len(pw_ids)} pathways with {disease}, the most specific being {_join(top)}")
        if more > 0:
            sentence += f" and {more} others"
        parts.append(sentence + ".")
    parts.append(f"The data shows {_count(len(direct), 'direct link')} and "
                 f"{_count(len(indirect), 'gene-pathway route')}.")
    parts.append(DISCLAIMER)
    return " ".join(parts)


def check_names(text: str, allowed_names: set[str]) -> bool:
    """Every capitalised term in a generated sentence must come from the input, or be a common word."""
    allowed_lower = {n.lower() for n in allowed_names}
    common = {"the", "a", "an", "this", "it", "and", "is", "to", "of", "in", "with", "from",
              "model", "scored", "data", "shows", "direct", "indirect", "pathway", "pathways",
              "connections", "computational", "hypothesis", "curated", "associations",
              "ctd", "not", "evidence", "that", "drug", "treats", "disease", "gene", "genes",
              "linked", "share", "shares", "connects", "connected", "no", "but", "can",
              "be", "shown", "at", "which", "also", "they", "them", "these", "pathways"}
    for token in re.findall(r"\b[A-Z][A-Za-z0-9\-]*\b", text):
        t = token.lower()
        if t not in common and t not in allowed_lower and not any(t in a for a in allowed_lower):
            return False
    return True


def check_numbers(text: str, allowed_numbers: set[str]) -> bool:
    """Every number in a generated sentence must equal a value the code computed."""
    found = re.findall(r"\d+(?:\.\d+)?", text)
    return all(n in allowed_numbers for n in found)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def headline(disease: str, paths: list[Path_]) -> str:
    """One short sentence for the top of a candidate card."""
    direct = sum(p.kind == "direct" for p in paths)
    routes = sum(p.kind == "indirect" for p in paths)
    if not paths:
        return f"No gene or pathway links {disease} in the data."
    return f"{disease}: {_count(direct, 'direct link')}, {_count(routes, 'gene-pathway route')}."


def _join(items: list[str], limit: int | None = None) -> str:
    """Join names; with a limit, show the first few and count the rest."""
    if limit is not None and len(items) > limit:
        shown = items[:limit]
        return ", ".join(shown) + f" and {len(items) - limit} others"
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _unique(items: list[str]) -> list[str]:
    seen, out = set(), []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out
