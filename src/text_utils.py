"""Abbreviation-safe sentence splitting, chunking, and extractor output parsing for PART."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from solver import ArgumentGraph

# Honorifics / abbreviations whose trailing period must NOT split a sentence
_ABBREV_RE = re.compile(
    r"\b(Dr|Prof|Mr|Mrs|Ms|Sgt|Lt|Capt|Rev|Jr|Sr|St|Gen|Col|Capt|No|vs|etc|e\.g|i\.e)\.",
    re.I,
)
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_DOT_TOKEN = "<DOT>"


def split_prompt_sentences(prompt: str) -> List[str]:
    """Split any PART prompt (canonical lines, numbered/bulleted lists, or prose paragraphs)
    into clean individual sentences without breaking titles (Dr., Prof., J. Smith) or e.g."""
    sentences: List[str] = []
    # Normalize line breaks inside the standard 3-line header so rules don't shatter mid-sentence
    # First split by blank lines (paragraphs)
    paragraphs = re.split(r"\n\s*\n", prompt.strip())
    for para in paragraphs:
        raw_lines = [l.strip() for l in para.splitlines() if l.strip()]
        if not raw_lines:
            continue
        # Heuristic: if lines look like individual list/fact items (Witness ...,
        # quoted testimony '"...", says witness X', - ..., 1. ..., or each ends cleanly)
        is_line_list = (
            len(raw_lines) >= 2
            and (
                all(re.match(r"^(Witness\s+|\"|[-*•]\s+|\d+[.)]\s+)", l) for l in raw_lines[: min(4, len(raw_lines))])
                or all(l.endswith((".", "?", "!")) for l in raw_lines[: min(4, len(raw_lines))])
            )
        )
        if is_line_list:
            blocks = raw_lines
        else:
            # Join soft-wrapped prose lines within the paragraph
            blocks = [" ".join(raw_lines)]

        for blk in blocks:
            # Strip leading list bullet or numbering like "12. " or "- "
            blk = re.sub(r"^(?:[-*•]\s+|\d+[.)]\s+)", "", blk).strip()
            if not blk:
                continue
            # Protect abbreviations & middle initials
            protected = _ABBREV_RE.sub(lambda m: m.group(1) + _DOT_TOKEN, blk)
            protected = _INITIAL_RE.sub(lambda m: m.group(1) + _DOT_TOKEN, protected)
            # Split on sentence-ending punctuation followed by whitespace + start of next sentence
            parts = re.split(r'(?<=[.!?])\s+(?=(?:["\'\(]?[A-Z0-9]|Witness\b))', protected)
            for p in parts:
                s = p.replace(_DOT_TOKEN, ".").strip()
                if s:
                    sentences.append(s)
    return sentences


def chunk_sentences(sentences: List[str], chunk_size: int = 16) -> List[List[str]]:
    return [sentences[i : i + chunk_size] for i in range(0, len(sentences), chunk_size)]


def build_extractor_prompt(sentences: List[str]) -> str:
    numbered_in = "\n".join(f"[{i+1}] {s}" for i, s in enumerate(sentences))
    return (
        "Extract the argumentation relation for each numbered sentence below.\n"
        "For each index [i], output EXACTLY ONE line:\n"
        "- `[i] A | <attacker> | <target>` if witness <attacker> accuses/attacks/discredits witness <target> "
        "(even in passive voice, attacker is ALWAYS the accuser and target is the accused)\n"
        "- `[i] C | <witness> | <claim>` if witness <witness> states a factual claim <claim> (not attacking another witness)\n"
        "- `[i] Q | <claim>` if the sentence is the final binary question asking whether <claim> can be believed\n"
        "- `[i] Q | MULTI` if the sentence is the final multi-label question asking which witnesses can be believed\n"
        "- `[i] N` if the sentence is background, rule, header, formatting instruction, or non-testimony metadata.\n"
        "Preserve exact witness names as written. Output nothing else.\n\n"
        f"{numbered_in}"
    )


def parse_extractor_output(
    text: str, expected_n: int
) -> Dict[int, Tuple[str, Optional[str], Optional[str]]]:
    """Parse model output lines `[i] A | X | Y`, `[i] C | X | claim`, `[i] Q | claim`, `[i] N`."""
    parsed: Dict[int, Tuple[str, Optional[str], Optional[str]]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^\[(\d+)\]\s*([ACQN])\b(.*)$", line)
        if not m:
            continue
        idx = int(m.group(1))
        if idx < 1 or idx > expected_n:
            continue
        kind = m.group(2)
        rest = m.group(3).strip()
        if kind == "N":
            parsed[idx] = ("N", None, None)
        elif kind == "Q":
            parts = [p.strip() for p in rest.lstrip("|").split("|")]
            claim = parts[0].strip().strip('"\' ') if parts else ""
            parsed[idx] = ("Q", claim, None)
        elif kind in ("A", "C"):
            parts = [p.strip() for p in rest.lstrip("|").split("|")]
            if len(parts) >= 2:
                arg1 = parts[0].strip().strip('"\' ')
                arg2 = "|".join(parts[1:]).strip().strip('"\' ').rstrip(".")
                if arg1 and arg2:
                    parsed[idx] = (kind, arg1, arg2)
    return parsed


def graph_from_triples(
    triples: List[Tuple[str, Optional[str], Optional[str]]],
    fallback_prompt: str = "",
) -> ArgumentGraph:
    """Assemble an ArgumentGraph from extracted (kind, arg1, arg2) triples."""
    g = ArgumentGraph()
    # Canonicalize case variations of the same witness name
    canonical_name: Dict[str, str] = {}

    def _canon(name: str) -> str:
        n = re.sub(r"\s+", " ", name.strip()).rstrip(".,;:")
        # Strip leading "Witness " only if name is not "Witness #12"
        if re.match(r"^Witness\s+(?!#?\d+$)", n, re.I):
            n = re.sub(r"^Witness\s+", "", n, flags=re.I).strip()
        key = n.lower()
        if key not in canonical_name:
            canonical_name[key] = n
        return canonical_name[key]

    # Pass 1: collect all actual testifying witnesses (speakers of A or C triples).
    # In PART, a person mentioned ONLY as an attack target who never gives testimony
    # is part of an irrelevant/dangling statement, NOT a witness node in the graph.
    speakers = set()
    for kind, a1, a2 in triples:
        if kind in ("A", "C") and a1 and a2:
            speakers.add(_canon(a1))

    g.witnesses = set(speakers)

    # Pass 2: add attacks only between testifying witnesses; otherwise record as distractor claim
    for kind, a1, a2 in triples:
        if kind == "A" and a1 and a2:
            att, tgt = _canon(a1), _canon(a2)
            if tgt in speakers:
                g.attacks.add((att, tgt))
            else:
                g.claims[att].append(f"{tgt} is not credible")
        elif kind == "C" and a1 and a2:
            wit = _canon(a1)
            g.claims[wit].append(a2)
        elif kind == "Q" and a1 and a1.upper() != "MULTI":
            g.target_claim = a1

    # Fallback target_claim extraction if Q line was missed
    if g.target_claim is None and fallback_prompt:
        for pat in (
            r'can we believe that (.+?)\?',
            r'believe that (.+?)\?',
            r'accept the claim:\s*"([^"]+)"',
            r'claim that (.+?)\s+be trusted\?',
            r'is it believable that (.+?)\?',
        ):
            m = re.search(pat, fallback_prompt, re.I)
            if m:
                g.target_claim = m.group(1).strip().rstrip("?.")
                break

    return g
