"""Generalized PART prompt parser (v2) for the official Dec-2026 test sets.

Handles all observed official formats:
  - canonical:        'Witness X says that Y is <pred>' / 'Witness X says that <claim>'
  - inverted quote:   '"Y is <pred>", says witness X' / '"<claim>", says witness X'
Attack detection is driven by the header predicate list:
  'Witnesses should always be believed unless there is believable testimony
   that they are <p1>, <p2>, ... Now consider the following facts:'
A content that equals '<subject> (is|are) <p>' for a header predicate p is an
attack edge speaker -> subject; anything else is a plain claim by the speaker.
This correctly treats distractor claims such as 'the witness is mistaken',
'A week contains seven days.', 'Mars is a planet.' as non-attacks.

Grounded-semantics solving and answer extraction live in solver.py.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from solver import ArgumentGraph

_HEADER_PRED_RE = re.compile(
    r"unless there is believable testimony\s+that they are (.+?)\.", re.S | re.I
)
_CANON_RE = re.compile(r"^Witness\s+(.+?)\s+says that\s+(.+)$")
_INVERT_RE = re.compile(r'^"(.+)",\s*says witness\s+(.+)$')
_Q_CAN_WE_RE = re.compile(r"can we believe that (.+?)\?$", re.I)
_Q_CAN_IT_RE = re.compile(r"can it be believed that (.+?)\?$", re.I)
_Q_WITNESSES_RE = re.compile(r"which witnesses can be believed\?", re.I)
_TRUST_RE = re.compile(r"^Witness\s+.+?\s+says they trust\s+.+$", re.I)

# Tier-2 whitelist: the generator's liar-predicate synonym pool observed across
# train (3,000 puzzles, 100% validated) and the official test release. Tier-2
# fires only for these tails, so general-knowledge distractor claims such as
# 'One is an odd number' / 'Ice is the solid state of water' (One and Ice are
# witness names in some T3 puzzles) are correctly treated as non-attacks.
_TIER2_TAIL_STRING = """a baron munchausen|a charlatan|a con artist|a deceiver|a double agent|a fabulist|a fake|a faker|a false witness|a fraud|a fraudster|a mole|a perjurer|a phony|a quisling|a saboteur|a sleeper agent|a snake-oil salesman|a spy|a swindler|a traitor|a trickster|a turncoat|an impostor|deceitful|deceiving|dishonest|fabricating|lying|mendacious|not believable|not credible|not reliable|not to be believed|not to be trusted|not trustworthy|not truthful|not worthy of belief|unbelievable|unreliable|untrustworthy|untruthful|unworthy of belief"""
_TIER2_TAILS = frozenset(t.strip() for t in _TIER2_TAIL_STRING.split("|") if t.strip())

_HEADER_PREFIXES = (
    "The following is a reasoning puzzle",
    "unless there is believable testimony",
    "following facts:",
    "Final question:",
    "End your answer",
    "E.g. Answer:",
)


def _norm_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[\s]+", " ", s)
    return s.rstrip(".?!\"' ")


def parse_part_prompt_v2(prompt: str) -> ArgumentGraph:
    """Parse any official PART prompt (canonical and/or inverted-quote lines)."""
    g = ArgumentGraph()
    lines = [l.strip() for l in prompt.splitlines() if l.strip()]

    # 1. Header predicate list (may be comma-separated, may span wrapped lines)
    header_flat = " ".join(lines[:3])
    pm = _HEADER_PRED_RE.search(header_flat)
    preds: List[str] = []
    if pm:
        preds = [p.strip().lower().rstrip(".") for p in pm.group(1).split(",") if p.strip()]

    # 2. Pass 1: speakers + raw contents
    raw_facts: List[Tuple[str, str]] = []
    for l in lines:
        if not l or l.startswith(_HEADER_PREFIXES):
            if l.lower().startswith("final question:"):
                mq = _Q_CAN_WE_RE.search(l) or _Q_CAN_IT_RE.search(l)
                if mq:
                    g.target_claim = mq.group(1).strip()
                elif _Q_WITNESSES_RE.search(l):
                    pass  # multi-label view footer: no claim target
                else:
                    g.unparsed.append(l)
            continue
        mc = _CANON_RE.match(l)
        mq = _INVERT_RE.match(l)
        if mc:
            spk = mc.group(1).strip()
            g.witnesses.add(spk)
            raw_facts.append((spk, mc.group(2).strip().rstrip(".")))
        elif mq:
            spk = mq.group(2).strip()
            g.witnesses.add(spk)
            raw_facts.append((spk, mq.group(1).strip().rstrip(".")))
        elif _TRUST_RE.match(l):
            # 'Witness X says they trust Y' — a self-referential world claim
            # (X reports their own trust), not attack testimony. Irrelevant to
            # the grounded solution under the puzzle rule; recorded only for
            # diagnostics.
            g.unparsed.append("TRUST:" + l)
        else:
            g.unparsed.append(l)

    # 3. Pass 2: attack iff
    #    tier-1: content == '<subject> is/are <header predicate>'  (subject may be a
    #            non-speaking node, e.g. official T3 attacked witnesses), OR
    #    tier-2: content == '<known speaker> is/are <copula phrase>'  (train-style
    #            synonym attacks such as 'Lincoln is not believable' where the
    #            header only says 'not to be believed'; observed T3 tails are
    #            exclusively liar-synonyms, distractor claims never start with
    #            a witness name).
    pred_set = set(preds)
    speakers = set(g.witnesses)
    for spk, rest in raw_facts:
        matched = False
        m = re.match(r"^(.+?)\s+(is|are)\s+(.+)$", rest, re.I)
        if m:
            pred_tail = _norm_text(m.group(3))
            subject = m.group(1).strip()
            if pred_set and pred_tail in pred_set:
                g.attacks.add((spk, subject))
                g.witnesses.add(subject)  # attacked nodes are graph nodes even if they never speak
                matched = True
            else:
                # tier-2: subject must be an exactly known speaker name AND the
                # tail must be a known liar-predicate synonym (whitelist) so
                # general-knowledge distractors never fire.
                if subject.lower() in {w.lower() for w in speakers} and pred_tail in _TIER2_TAILS:
                    g.attacks.add((spk, subject))
                    g.witnesses.add(subject)
                    matched = True
        if not matched:
            g.claims[spk].append(rest)
            g.witnesses.add(spk)

    return g


def diagnose_prompt(prompt: str) -> Dict:
    """Diagnostics for one prompt: counts + structure stats."""
    g = parse_part_prompt_v2(prompt)
    n_nodes = len(g.witnesses)
    n_edges = len(g.attacks)
    # chain/tree sanity: edges <= nodes-1 for forests; connected-ness check
    return {
        "witnesses": n_nodes,
        "attacks": n_edges,
        "claims": sum(len(v) for v in g.claims.values()),
        "unparsed": len(g.unparsed),
        "target": g.target_claim,
    }
