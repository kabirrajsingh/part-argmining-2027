"""Exact Dung grounded-semantics solver and baseline canonical parser for PART."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass
class ArgumentGraph:
    witnesses: Set[str] = field(default_factory=set)
    # Directed edges (attacker, target): attacker renders target unbelievable
    attacks: Set[Tuple[str, str]] = field(default_factory=set)
    # witness -> list of factual claims asserted by that witness
    claims: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    # target claim asked about in Task 1 (binary_prompt), if present
    target_claim: Optional[str] = None
    # witness explicitly identified as making the target claim (optional shortcut)
    target_witness: Optional[str] = None
    # any unparsed sentences/lines for diagnostics
    unparsed: List[str] = field(default_factory=list)


@dataclass
class GroundedSolution:
    believable: Set[str]
    unbelievable: Set[str]
    undecided: Set[str]
    binary_answer: Optional[str] = None  # "yes" or "no"


def _norm_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[\s]+", " ", s)
    return s.rstrip(".?!\"' ")


def solve_grounded(graph: ArgumentGraph) -> GroundedSolution:
    """Compute exact Dung grounded extension on any directed attack graph.

    For acyclic graphs (chains, trees, DAGs), undecided is always empty and
    the solution is unique. For graphs with accidental cycles (e.g. noisy LLM
    extraction), grounded semantics still converges cleanly and reports cycles
    via `undecided`.
    """
    witnesses = set(graph.witnesses)
    attackers_of: Dict[str, Set[str]] = defaultdict(set)
    for attacker, target in graph.attacks:
        if not attacker or not target:
            continue
        if not graph.witnesses:
            witnesses.add(attacker)
            witnesses.add(target)
        if attacker in witnesses and target in witnesses:
            attackers_of[target].add(attacker)

    in_set: Set[str] = set()
    out_set: Set[str] = set()

    changed = True
    while changed:
        changed = False
        for w in witnesses:
            if w in in_set or w in out_set:
                continue
            atts = attackers_of.get(w, set())
            if all(a in out_set for a in atts):
                in_set.add(w)
                changed = True
            elif any(a in in_set for a in atts):
                out_set.add(w)
                changed = True

    undecided = witnesses - in_set - out_set

    # Resolve Task 1 binary answer if target_witness or target_claim is known
    binary_answer: Optional[str] = None
    in_lower = {w.lower() for w in in_set}

    if graph.target_witness:
        binary_answer = "yes" if graph.target_witness.lower() in in_lower else "no"
    elif graph.target_claim:
        q_norm = _norm_text(graph.target_claim)
        holders: List[str] = []
        # Exact normalized match first
        for w, clist in graph.claims.items():
            for cl in clist:
                if _norm_text(cl) == q_norm:
                    holders.append(w)
                    break
        # Fallback: substring / high token-overlap match for paraphrased claims
        if not holders and q_norm:
            q_toks = set(re.findall(r"[a-z0-9]+", q_norm))
            best_score = 0.0
            best_holders: List[str] = []
            for w, clist in graph.claims.items():
                for cl in clist:
                    c_norm = _norm_text(cl)
                    if q_norm in c_norm or c_norm in q_norm:
                        score = 0.95
                    else:
                        c_toks = set(re.findall(r"[a-z0-9]+", c_norm))
                        if not q_toks or not c_toks:
                            score = 0.0
                        else:
                            score = len(q_toks & c_toks) / len(q_toks | c_toks)
                    if score > best_score and score >= 0.5:
                        best_score = score
                        best_holders = [w]
                    elif score == best_score and score >= 0.5 and w not in best_holders:
                        best_holders.append(w)
            holders = best_holders

        if holders:
            binary_answer = "yes" if any(w.lower() in in_lower for w in holders) else "no"
        else:
            binary_answer = "no"

    return GroundedSolution(
        believable=in_set,
        unbelievable=out_set,
        undecided=undecided,
        binary_answer=binary_answer,
    )


# --- Baseline Canonical Rule-Based Parser (used as Baseline A & structural verifier) ---

_ATTACK_VERBS = (
    r"is|are|was|were|has|does|cannot|can't|will|won't|tells|lies|fabricates|"
    r"deceives|misleads|cheats|fakes|invents|falsifies|perjures|betrays"
)


def parse_canonical_prompt(prompt: str) -> ArgumentGraph:
    """Strict regex parser for canonical PART prompts ('Witness X says that ...')."""
    g = ArgumentGraph()
    lines = [l.strip() for l in prompt.splitlines() if l.strip()]

    raw_facts: List[Tuple[str, str]] = []
    for l in lines:
        if l.startswith("Witness "):
            m = re.match(r"^Witness\s+(.+?)\s+says that\s+(.+)$", l)
            if m:
                spk = m.group(1).strip()
                rest = m.group(2).strip().rstrip(".")
                g.witnesses.add(spk)
                raw_facts.append((spk, rest))
            else:
                g.unparsed.append(l)
        elif re.match(r"^Final question:", l, re.I):
            mq = re.search(r"can we believe that (.+?)\?$", l, re.I)
            if mq:
                g.target_claim = mq.group(1).strip()

    # Sort witness names longest-first so multi-word names match properly
    sorted_witnesses = sorted(g.witnesses, key=len, reverse=True)
    witness_lookup = {w.lower(): w for w in g.witnesses}

    for spk, rest in raw_facts:
        matched_target: Optional[str] = None
        for cand in sorted_witnesses:
            # Match "<Target> <attack_verb> ..."
            pat = rf"^{re.escape(cand)}\s+(?:{_ATTACK_VERBS})\b"
            if re.match(pat, rest, re.I):
                matched_target = witness_lookup[cand.lower()]
                break
        if matched_target is not None:
            g.attacks.add((spk, matched_target))
        else:
            g.claims[spk].append(rest)

    return g


def graphs_match(g1: ArgumentGraph, g2: ArgumentGraph) -> bool:
    """Check if two ArgumentGraphs have the same witness set and directed attack edges."""
    w1 = {w.lower() for w in g1.witnesses}
    w2 = {w.lower() for w in g2.witnesses}
    e1 = {(a.lower(), t.lower()) for a, t in g1.attacks}
    e2 = {(a.lower(), t.lower()) for a, t in g2.attacks}
    return w1 == w2 and e1 == e2
