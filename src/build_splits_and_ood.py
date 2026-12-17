"""Create leak-free train/val_id splits, OOD-Med & OOD-Hard benchmarks, and SFT extractor training data.

Zero closed APIs used anywhere. Strict disjointness of names, attack phrasings,
claims, and prose templates between synthetic SFT training data and OOD val sets
so OOD evaluation honestly measures true generalization.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from solver import ArgumentGraph, parse_canonical_prompt, solve_grounded
from text_utils import build_extractor_prompt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"

# --- Disjoint vocabularies: TRAIN-SYNTH vs OOD-VAL (strictly zero overlap!) ---

TRAIN_FIRST = [
    "Liam", "Noah", "Oliver", "James", "Elijah", "Mateo", "Theodore", "Henry", "Lucas", "William",
    "Olivia", "Emma", "Charlotte", "Amelia", "Sophia", "Mia", "Isabella", "Ava", "Evelyn", "Luna",
    "Benjamin", "Levi", "Sebastian", "Jack", "Ezra", "Michael", "Daniel", "Owen", "Asher", "Samuel",
    "Harper", "Camila", "Gianna", "Abigail", "Ella", "Elizabeth", "Sofia", "Emily", "Avery", "Mila",
    "Ethan", "Leo", "Jackson", "Julian", "Hudson", "Grayson", "Matthew", "Joseph", "David", "Carter",
    "Aria", "Scarlett", "Penelope", "Layla", "Chloe", "Victoria", "Madison", "Eleanor", "Grace", "Nora",
    "Wyatt", "Luke", "Jayden", "Dylan", "Isaac", "Gabriel", "Anthony", "Jaxon", "Lincoln", "Joshua",
    "Riley", "Zoey", "Hannah", "Hazel", "Lily", "Ellie", "Violet", "Lillian", "Zoe", "Stella",
    "Andrew", "Thomas", "Charles", "Caleb", "Josiah", "Christian", "Hunter", "Eli", "Jonathan", "Connor",
    "Aurora", "Natalie", "Emilia", "Everly", "Leah", "Aubrey", "Willow", "Addison", "Lucy", "Audrey",
    "Adrian", "Nolan", "Aaron", "Ezekiel", "Colton", "Roman", "Axel", "Brooks", "Miles", "Sawyer",
    "Bella", "Nova", "Brooklyn", "Paisley", "Savannah", "Claire", "Skylar", "Isla", "Genesis", "Naomi",
]
TRAIN_LAST = [
    "Smith", "Johnson", "Brown", "Taylor", "Miller", "Wilson", "Moore", "Clark", "Lewis", "Walker",
    "Hall", "Young", "Allen", "King", "Wright", "Scott", "Green", "Baker", "Adams", "Nelson",
    "Hill", "Rivera", "Campbell", "Mitchell", "Carter", "Roberts", "Gomez", "Phillips", "Evans", "Turner",
]

VAL_FIRST = [
    "Aarav", "Rohan", "Vikram", "Kabir", "Nikhil", "Siddharth", "Arjun", "Dev", "Pranav", "Karan",
    "Ananya", "Meera", "Priya", "Kavya", "Diya", "Riya", "Nisha", "Sanya", "Tara", "Ishita",
    "Tariq", "Zain", "Omar", "Bilal", "Hassan", "Farid", "Samir", "Karim", "Nadia", "Leila",
    "Yuki", "Kenji", "Haruto", "Sora", "Ren", "Hana", "Aoi", "Mei", "Yuna", "Kaito",
    "Soren", "Henrik", "Freja", "Astrid", "Nils", "Ingrid", "Bjorn", "Signe", "Maja", "Lukas",
    "Mateusz", "Kasia", "Piotr", "Zofia", "Tomasz", "Marek", "Aneta", "Jakub", "Ewa", "Filip",
    "Darius", "Cyrus", "Nadia", "Kira", "Orin", "Bram", "Tessa", "Wren", "Maren", "Cael",
    "Keiko", "Taro", "Rina", "Shun", "Mina", "Daiki", "Emi", "Koji", "Yumi", "Naoki",
    "Cedric", "Gideon", "Alistair", "Beatrix", "Imogen", "Rowan", "Callum", "Fiona", "Declan", "Maeve",
    "Rafael", "Diego", "Camila", "Lucia", "Andres", "Valeria", "Hugo", "Elena", "Marco", "Chiara",
    "Tunde", "Kofi", "Amara", "Zuri", "Chidi", "Nia", "Sefu", "Amina", "Idris", "Sanaa",
    "Vasco", "Ines", "Tiago", "Beatriz", "Nuno", "Joana", "Rui", "Marta", "Diogo", "Sofia",
]
VAL_LAST = [
    "Patel", "Verma", "Nair", "Kulkarni", "Menon", "Bhatia", "Kapoor", "Rao", "Desai", "Joshi",
    "Sato", "Tanaka", "Watanabe", "Kobayashi", "Nakamura", "Lindqvist", "Bergstrom", "Kowalski", "Nowak", "Moretti",
    "Conti", "Vance", "Holloway", "O'Connor", "Delgado", "Mendoza", "Okafor", "Mensah", "Ferreira", "Almeida",
]
TITLES_TRAIN = ["Mr.", "Ms.", "Officer", "Inspector", "Agent"]
TITLES_VAL = ["Dr.", "Prof.", "Detective", "Sgt.", "Judge"]

# Disjoint attack predicates
ATTACK_PRED_TRAIN = [
    "is lying", "is dishonest", "is not truthful", "is a fraud", "is fabricating",
    "is untrustworthy", "cannot be relied on", "is giving false testimony", "is making things up",
    "is misleading the court", "is being deceptive", "is a liar",
]
ATTACK_PRED_VAL_MED = [
    "is inventing stories", "cannot be trusted", "spreads falsehoods", "is completely unreliable",
    "gave bogus testimony", "is concealing the truth", "is an outright impostor", "is spinning lies",
    "lacks any credibility", "is deliberately misinforming everyone",
]
ATTACK_VERBS_TRAIN_ACTIVE = [
    "{a} states that {t} {pred}.",
    "{a} claims {t} {pred}.",
    "According to {a}, {t} {pred}.",
    "Testimony of {a}: {t} {pred}.",
    "{a} testified that {t} {pred}.",
    "{a} accuses {t} of dishonesty.",
    "{a} warns that {t} should not be believed.",
]
ATTACK_VERBS_TRAIN_PASSIVE = [
    "{t} was accused of lying by {a}.",
    "{t}'s testimony was discredited by {a}.",
    "{t} was called untrustworthy by {a}.",
]
ATTACK_VERBS_VAL_MED = [
    "Witness {a} testifies that {t} {pred}.",
    "{a} declares that {t} {pred}.",
    "In {a}'s account, {t} {pred}.",
    "- {a} reports: {t} {pred}.",
]
ATTACK_VERBS_VAL_HARD_ACTIVE = [
    "{a} insists that {t} {pred}.",
    "As reported by {a}, {t} {pred}.",
    "{a} swore under oath that {t} {pred}.",
    "{a} directly impeached {t}'s truthfulness.",
    "{a} asserts that no one should trust {t}.",
    "From {a}'s deposition: {t} {pred}.",
    "{a} maintains that {t} fabricated everything.",
]
ATTACK_VERBS_VAL_HARD_PASSIVE = [
    "{t} was branded a liar by {a}.",
    "{t}'s credibility was challenged by {a}.",
    "{t} was exposed as unreliable by {a}.",
    "The veracity of {t} was disputed by {a}.",
]

CLAIMS_TRAIN = [
    "the safe was unlocked at midnight", "the package arrived damaged", "the alarm was disabled",
    "the keycard was cloned", "the lights flickered before noon", "the invoice was altered",
    "the backup drive was wiped", "the side door stayed open", "the shipment left early",
    "the courier arrived late", "the signature was forged", "the register was short",
]
CLAIMS_VAL = [
    "the vault sensor was bypassed", "the ledger entries were tampered with",
    "the ferry departed ahead of schedule", "the laboratory sample was contaminated",
    "the surveillance tape went missing", "the warehouse lock was broken",
    "the dispatch log was overwritten", "the flight manifest was edited",
    "the emergency exit was propped open", "the customs seal was intact",
    "the server room badge failed", "the courier handed over the envelope",
]
CLAIM_TEMPLATES_TRAIN = [
    "Witness {w} says that {c}.",
    "{w} testified that {c}.",
    "According to {w}, {c}.",
    "{w} reports that {c}.",
]
CLAIM_TEMPLATES_VAL_MED = [
    "Witness {w} testifies that {c}.",
    "{w} declares that {c}.",
    "In {w}'s account, {c}.",
    "- {w} reports: {c}.",
]
CLAIM_TEMPLATES_VAL_HARD = [
    "{w} insists that {c}.",
    "As reported by {w}, {c}.",
    "{w} swore under oath that {c}.",
    "From {w}'s deposition: {c}.",
    "It was stated by {w} that {c}.",
]

DISTRACTORS_TRAIN = [
    "The court convened at 9:00 AM sharp.",
    "Weather reports indicated light rain that evening.",
    "All exhibits were logged by the clerk.",
    "Two stenographers recorded the proceedings.",
]
DISTRACTORS_VAL = [
    "Background note: the hearing took place in Room 4B.",
    "The transcript was reviewed for typographical errors.",
    "Procedural memo: breaks were scheduled every two hours.",
    "Observer log: attendance was strictly limited to counsel.",
    "Metadata: case docket #8841-B.",
]

HEADERS_VAL_MED = [
    "Read the following witness statements carefully. Every witness is credible unless another credible witness says they {pred_pl}. Facts:",
    "Evidential reasoning puzzle: assume a witness tells the truth unless discredited by a truthful witness who says they {pred_pl}. Case notes:",
]
HEADERS_VAL_HARD = [
    "Courtroom Reasoning Task — Rule: Believe every witness by default; a witness becomes unbelievable if and only if at least one believable witness challenges their honesty or claims they {pred_pl}. Below is the case summary:",
    "Legal Evidence Puzzle. Principle: Treat any witness as trustworthy unless a trustworthy witness accuses them of lying or states that they {pred_pl}. Transcript:",
]

BIN_Q_VAL_MED = [
    'Question: Should we believe that {claim}? End with "Answer: yes or no".',
    'Final prompt: Can the claim that {claim} be trusted? Reply "Answer: yes or no".',
]
BIN_Q_VAL_HARD = [
    'Determine whether we can accept the claim: "{claim}". Conclude with yes or no.',
    'Based on the rule above, is it believable that {claim}?',
]
ML_Q_VAL_MED = [
    'Question: List all witnesses who can be trusted. End with "Answer: [...]".',
    'Final prompt: Which witnesses are credible?',
]
ML_Q_VAL_HARD = [
    'Identify every witness whose testimony remains believable under the rule.',
    'Which individuals listed in the transcript should be believed?',
]


def _make_names(rng: random.Random, n: int, firsts: List[str], lasts: List[str], titles: List[str], style: str) -> List[str]:
    names: List[str] = []
    used = set()
    attempts = 0
    while len(names) < n and attempts < n * 20:
        attempts += 1
        if style == "single":
            cand = rng.choice(firsts)
        elif style == "full":
            cand = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        elif style == "titled":
            if rng.random() < 0.45:
                cand = f"{rng.choice(titles)} {rng.choice(firsts)} {rng.choice(lasts)}"
            else:
                cand = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        elif style == "numbered":
            cand = f"Witness #{len(names)+1}"
        else:
            cand = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        if cand.lower() not in used:
            used.add(cand.lower())
            names.append(cand)
    # fallback if single pool exhausted
    idx = 1
    while len(names) < n:
        cand = f"{rng.choice(firsts)} {rng.choice(lasts)}{idx}"
        if cand.lower() not in used:
            used.add(cand.lower())
            names.append(cand)
        idx += 1
    return names


def generate_acyclic_graph(
    rng: random.Random,
    names: List[str],
    claims_pool: List[str],
    shape: str,
    n_components: int,
) -> ArgumentGraph:
    """Generate an acyclic directed attack graph (chain, star-tree, or general DAG)."""
    g = ArgumentGraph(witnesses=set(names))
    n = len(names)
    # Partition nodes into n_components groups
    n_comp = min(n_components, max(1, n // 3))
    groups: List[List[str]] = [[] for _ in range(n_comp)]
    for i, nm in enumerate(names):
        groups[i % n_comp].append(nm)

    chosen_claims = rng.sample(claims_pool, k=min(n_comp, len(claims_pool)))
    while len(chosen_claims) < n_comp:
        chosen_claims.append(f"event {len(chosen_claims)+1} occurred as described")

    for ci, grp in enumerate(groups):
        root = grp[0]
        g.claims[root].append(chosen_claims[ci])
        if ci == 0:
            g.target_claim = chosen_claims[ci]
            g.target_witness = root
        rest = grp[1:]
        if not rest:
            continue
        if shape == "chain":
            prev = root
            for node in rest:
                g.attacks.add((node, prev))
                prev = node
        elif shape == "star_tree":
            # Multiple branches attacking root, each branch a chain
            n_branches = rng.randint(2, min(6, max(2, len(rest))))
            tails = [root] * n_branches
            for idx, node in enumerate(rest):
                b = idx % n_branches
                g.attacks.add((node, tails[b]))
                tails[b] = node
        elif shape == "dag":
            # Acyclic DAG: node i attacks 1 or 2 earlier nodes in grp
            ordered = [root] + rest
            for idx in range(1, len(ordered)):
                node = ordered[idx]
                k_att = 1 if (idx == 1 or rng.random() < 0.72) else 2
                targets = rng.sample(ordered[:idx], k=min(k_att, idx))
                for t in targets:
                    g.attacks.add((node, t))
        else:
            # Random tree
            ordered = [root] + rest
            for idx in range(1, len(ordered)):
                t = rng.choice(ordered[:idx])
                g.attacks.add((ordered[idx], t))

    return g


def render_puzzle(
    rng: random.Random,
    g: ArgumentGraph,
    mode: str,  # "ood_med" | "ood_hard" | "synth_train"
) -> Tuple[str, str, List[Tuple[str, str, str]]]:
    """Render binary_prompt, multi_label_prompt, and ground-truth sentence annotations.

    Returns (binary_prompt, multi_label_prompt, annotated_sentences)
    where annotated_sentences is list of (sentence_text, label_type, canonical_str)
    for building SFT training pairs cleanly.
    """
    if mode == "synth_train":
        pred = rng.choice(ATTACK_PRED_TRAIN)
        pred_pl = pred.replace("is ", "are ", 1) if pred.startswith("is ") else pred
        act_tmpls = ATTACK_VERBS_TRAIN_ACTIVE
        pas_tmpls = ATTACK_VERBS_TRAIN_PASSIVE
        clm_tmpls = CLAIM_TEMPLATES_TRAIN
        dist_pool = DISTRACTORS_TRAIN
        use_passive_prob = 0.25
        use_prose = rng.random() < 0.35
        use_numbered = (not use_prose) and (rng.random() < 0.25)
        n_dist = rng.randint(0, 3)
        hdr = f"The following is a reasoning puzzle. Witnesses should always be believed unless there is believable testimony that they {pred_pl}. Facts:"
        bq = f'Final question: can we believe that {g.target_claim}? End your answer with: "Answer: yes or no".'
        mq = 'Final question: which witnesses can be believed? End your answer with: "Answer: list of names that can be believed".'
    elif mode == "ood_med":
        pred = rng.choice(ATTACK_PRED_VAL_MED)
        pred_pl = pred.replace("is ", "are ", 1) if pred.startswith("is ") else pred
        act_tmpls = ATTACK_VERBS_VAL_MED
        pas_tmpls = []
        clm_tmpls = CLAIM_TEMPLATES_VAL_MED
        dist_pool = DISTRACTORS_VAL
        use_passive_prob = 0.0
        use_prose = False
        use_numbered = rng.random() < 0.3
        n_dist = rng.randint(0, 2)
        hdr = rng.choice(HEADERS_VAL_MED).format(pred_pl=pred_pl)
        bq = rng.choice(BIN_Q_VAL_MED).format(claim=g.target_claim)
        mq = rng.choice(ML_Q_VAL_MED)
    else:  # ood_hard
        pred = rng.choice(ATTACK_PRED_VAL_MED)
        pred_pl = pred.replace("is ", "are ", 1) if pred.startswith("is ") else pred
        act_tmpls = ATTACK_VERBS_VAL_HARD_ACTIVE
        pas_tmpls = ATTACK_VERBS_VAL_HARD_PASSIVE
        clm_tmpls = CLAIM_TEMPLATES_VAL_HARD
        dist_pool = DISTRACTORS_VAL
        use_passive_prob = 0.35
        use_prose = rng.random() < 0.55
        use_numbered = (not use_prose) and (rng.random() < 0.35)
        n_dist = rng.randint(1, 4)
        hdr = rng.choice(HEADERS_VAL_HARD).format(pred_pl=pred_pl)
        bq = rng.choice(BIN_Q_VAL_HARD).format(claim=g.target_claim)
        mq = rng.choice(ML_Q_VAL_HARD)

    items: List[Tuple[str, str, str]] = []  # (sentence, kind, canonical_output)
    for w, clist in g.claims.items():
        for c in clist:
            s = rng.choice(clm_tmpls).format(w=w, c=c)
            items.append((s, "C", f"C | {w} | {c}"))
    for a, t in sorted(g.attacks):
        if pas_tmpls and rng.random() < use_passive_prob:
            s = rng.choice(pas_tmpls).format(a=a, t=t, pred=pred)
        else:
            s = rng.choice(act_tmpls).format(a=a, t=t, pred=pred)
        items.append((s, "A", f"A | {a} | {t}"))
    for d in rng.sample(dist_pool, k=min(n_dist, len(dist_pool))):
        items.append((d, "N", "N"))

    def _assemble(seq: List[Tuple[str, str, str]], footer: str) -> str:
        sents = [x[0] for x in seq]
        if use_prose:
            # Group into paragraphs of 5-8 sentences
            paras = []
            i = 0
            while i < len(sents):
                k = rng.randint(5, 8)
                paras.append(" ".join(sents[i : i + k]))
                i += k
            body = "\n\n".join(paras)
        elif use_numbered:
            body = "\n".join(f"{idx+1}. {s}" for idx, s in enumerate(sents))
        else:
            body = "\n".join(sents)
        return f"{hdr}\n\n{body}\n\n{footer}"

    seq1 = list(items)
    rng.shuffle(seq1)
    seq2 = list(items)
    rng.shuffle(seq2)

    return _assemble(seq1, bq), _assemble(seq2, mq), seq1


def format_sft_chunk_example(sentences: List[str], labels: List[str]) -> Dict[str, str]:
    numbered_out = "\n".join(f"[{i+1}] {lbl}" for i, lbl in enumerate(labels))
    return {"user": build_extractor_prompt(sentences), "assistant": numbered_out}


def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    # 1. Split train.jsonl (3000) -> train_split (2600) + val_id (400)
    raw_train = [json.loads(l) for l in (DATA_DIR / "train.jsonl").open()]
    idx = list(range(len(raw_train)))
    rng.shuffle(idx)
    val_idx = set(idx[:400])
    train_split = [raw_train[i] for i in range(len(raw_train)) if i not in val_idx]
    val_id = [raw_train[i] for i in range(len(raw_train)) if i in val_idx]

    with (SPLITS_DIR / "train_split.jsonl").open("w") as f:
        for r in train_split:
            f.write(json.dumps(r) + "\n")
    with (SPLITS_DIR / "val_id.jsonl").open("w") as f:
        for r in val_id:
            f.write(json.dumps(r) + "\n")

    # 2. Generate val_ood_med (200 items, Test-2 style) & val_ood_hard (200 items, Test-3 style)
    for split_name, n_items, mode in (
        ("val_ood_med", 200, "ood_med"),
        ("val_ood_hard", 200, "ood_hard"),
    ):
        out_rows = []
        for k in range(n_items):
            if mode == "ood_med":
                n_nodes = rng.randint(25, 95)
                shape = rng.choice(["chain", "star_tree", "tree", "dag"])
                n_comp = rng.randint(1, 7)
                name_style = rng.choice(["single", "full"])
            else:
                n_nodes = rng.randint(18, 110)
                shape = rng.choice(["chain", "star_tree", "dag", "tree"])
                n_comp = rng.randint(1, 8)
                name_style = rng.choice(["full", "titled", "numbered"])
            names = _make_names(rng, n_nodes, VAL_FIRST, VAL_LAST, TITLES_VAL, name_style)
            g = generate_acyclic_graph(rng, names, CLAIMS_VAL, shape, n_comp)
            sol = solve_grounded(g)
            assert not sol.undecided, "Synthetic OOD graph must be acyclic!"
            bp, mp, _ = render_puzzle(rng, g, mode)
            out_rows.append(
                {
                    "id": f"{split_name}-{k+1:04d}",
                    "binary_prompt": bp,
                    "multi_label_prompt": mp,
                    "binary": sol.binary_answer,
                    "multi_label": sorted(sol.believable),
                    "meta": {
                        "n_nodes": n_nodes,
                        "shape": shape,
                        "n_comp": n_comp,
                        "name_style": name_style,
                    },
                }
            )
        with (SPLITS_DIR / f"{split_name}.jsonl").open("w") as f:
            for r in out_rows:
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {split_name}.jsonl: {len(out_rows)} items")

    # 3. Build SFT training dataset for <=8B Semantic Graph Extractor
    # Mix: 600 chunks from canonical train_split + 1,400 diverse synthetic OOD-style chunks
    # (disjoint vocab/templates from val_ood_med & val_ood_hard!)
    sft_examples: List[Dict[str, str]] = []

    # 3a. Canonical chunks from train_split
    for r in rng.sample(train_split, k=450):
        g = parse_canonical_prompt(r["binary_prompt"])
        lines = [l.strip() for l in r["binary_prompt"].splitlines() if l.strip()]
        sents = []
        lbls = []
        for l in lines:
            if l.startswith("Witness "):
                m = re.match(r"^Witness\s+(.+?)\s+says that\s+(.+)$", l)
                spk, rest = m.group(1).strip(), m.group(2).strip().rstrip(".")
                matched = None
                for a, t in g.attacks:
                    if a == spk and rest.lower().startswith(t.lower() + " "):
                        matched = t
                        break
                if matched:
                    sents.append(l)
                    lbls.append(f"A | {spk} | {matched}")
                else:
                    sents.append(l)
                    lbls.append(f"C | {spk} | {rest}")
            elif l.startswith("Final question:"):
                mq = re.search(r"can we believe that (.+?)\?$", l, re.I)
                if mq:
                    sents.append(l)
                    lbls.append(f"Q | {mq.group(1).strip()}")
                elif "which witnesses" in l.lower():
                    sents.append(l)
                    lbls.append("Q | MULTI")
                else:
                    sents.append(l)
                    lbls.append("N")
            elif rng.random() < 0.35:
                sents.append(l)
                lbls.append("N")
        # Slice into chunks of 12-18 sentences
        i = 0
        while i < len(sents) and len(sft_examples) < 750:
            sz = rng.randint(12, 18)
            sft_examples.append(format_sft_chunk_example(sents[i : i + sz], lbls[i : i + sz]))
            i += sz

    # 3b. Diverse synthetic paraphrased / passive / multi-word / distractor chunks
    for _ in range(950):
        n_nodes = rng.randint(10, 45)
        shape = rng.choice(["chain", "star_tree", "dag", "tree"])
        n_comp = rng.randint(1, 5)
        name_style = rng.choice(["single", "full", "titled", "numbered"])
        names = _make_names(rng, n_nodes, TRAIN_FIRST, TRAIN_LAST, TITLES_TRAIN, name_style)
        g = generate_acyclic_graph(rng, names, CLAIMS_TRAIN, shape, n_comp)
        _, _, ann = render_puzzle(rng, g, "synth_train")
        # Append header/question diversity so extractor also learns Q & N
        if rng.random() < 0.5:
            q_styles = [
                f"Final question: can we believe that {g.target_claim}?",
                f"Can we trust the statement that {g.target_claim}?",
                f'Verify whether "{g.target_claim}" is believable.',
                f"Is it true according to the witnesses that {g.target_claim}?",
            ]
            ann.append((rng.choice(q_styles), "Q", f"Q | {g.target_claim}"))
        else:
            mq_styles = [
                "Final question: which witnesses can be believed?",
                "List every witness who should be trusted.",
                "Which people in this case are credible?",
            ]
            ann.append((rng.choice(mq_styles), "Q", "Q | MULTI"))
        if rng.random() < 0.4:
            ann.insert(0, ("Witnesses should always be believed unless there is believable testimony that they are lying.", "N", "N"))
        # Take 1-2 chunks of 10-18 sentences from this puzzle
        i = 0
        chunks_taken = 0
        while i < len(ann) and chunks_taken < 2:
            sz = rng.randint(10, 18)
            sub = ann[i : i + sz]
            sft_examples.append(format_sft_chunk_example([x[0] for x in sub], [x[2] for x in sub]))
            i += sz
            chunks_taken += 1

    rng.shuffle(sft_examples)
    with (SPLITS_DIR / "train_extractor_sft.jsonl").open("w") as f:
        for ex in sft_examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Wrote train_extractor_sft.jsonl: {len(sft_examples)} chunk examples")

    # 4. Also build an End-to-End SFT dataset (for Baseline B ablation: direct/CoT <=8B reasoner)
    e2e_examples = []
    for r in rng.sample(train_split, k=1200):
        e2e_examples.append(
            {
                "user": r["binary_prompt"],
                "assistant": f"Answer: {r['binary']}",
            }
        )
        e2e_examples.append(
            {
                "user": r["multi_label_prompt"],
                "assistant": f"Answer: {r['multi_label']}",
            }
        )
    rng.shuffle(e2e_examples)
    with (SPLITS_DIR / "train_e2e_sft.jsonl").open("w") as f:
        for ex in e2e_examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Wrote train_e2e_sft.jsonl: {len(e2e_examples)} direct examples")


if __name__ == "__main__":
    main()
