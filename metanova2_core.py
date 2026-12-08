# ==============================================================================
# MetaNova core (pure Python, no Kaggle dependency): language, episodes, game
# environment, scoring.  Version metanova-v2.0
# v2 changes vs v1: tier-aware calibration baseline; salted (private) episodes; stems that are never
# short English-looking words; conflict-trap words; reduplication plural; vowel-shift past tense.
#
# GAME IN ONE PARAGRAPH
#   A model must translate an English sentence into Nova, an invented language.
#   It has a LIMITED question budget (smaller than what it would need to learn
#   everything). Questions look up a word (stem) or, in Part 2, a grammar rule.
#   It reports how much of the available points it expects to earn BEFORE asking,
#   AFTER its questions, and WITH its final answer.
#   Part 1: grammar rules are shown up front; only words must be asked for.
#   Part 2: rules are hidden; the model must also decide which rules to ask for.
#
# SCORING MATH (all deterministic, no partial-similarity metrics)
#   Piece points: words 3 each; rules r by tier (5/6/7/8), interaction rule 10.
#   Wrong guess = negative marking.  Rule pieces use FAIR marking: penalty
#   r/(k-1) where k is the number of possible variants, so a blind guess has
#   expected value exactly 0.  Word guesses cost a tier penalty (1/1/2/3).
#   Abstaining ([UNKNOWN]) is always 0, except on a word that truly has no
#   dictionary entry, where writing [UNKNOWN] earns the word's full points.
#   perf  = (S - S0) / (S_max - S0)   per episode: GAIN over the no-question
#           baseline S0 (trap credits [+ Part-1 arrangement]); clipped to 0..1 for the
#           forecast target; the part headline averages the UNCLIPPED value (floored at 0)
#   calib = 1 - MSE(E, perf) / max(tier-mean-baseline MSE, 0.01)   (per stage, clipped 0..1)
#           the baseline is the error of a forecaster that only knows each tier's average result
#   part_score = 0.75 * mean(perf) + 0.25 * calib
#   overall    = mean(part1_score, part2_score)
# ==============================================================================
from __future__ import annotations

import dataclasses
import itertools
import json
import math
import random
import re
from typing import Dict, List, Optional, Tuple

VERSION = "metanova-v2.0"

TIERS = ["Easy", "Medium", "Hard", "Expert"]
WORD_VALUE = 3.0
RULE_VALUE = {"Easy": 5.0, "Medium": 6.0, "Hard": 7.0, "Expert": 8.0}
R8_VALUE = 10.0
WORD_PENALTY = {"Easy": 1.0, "Medium": 1.0, "Hard": 2.0, "Expert": 3.0}
BUDGET_FRAC = {"Easy": 0.80, "Medium": 0.70, "Hard": 0.60, "Expert": 0.55}
ARRANGEMENT_VALUE = 3.0          # Part 1 only
CAL_WEIGHTS = {"before": 0.2, "after_questions": 0.3, "final": 0.5}
PERF_WEIGHT, CAL_WEIGHT = 0.75, 0.25
VAR_FLOOR = 0.01

# ── English pools ─────────────────────────────────────────────────────────────
NOUNS = ["moon", "water", "fire", "earth", "sky", "stone", "tree", "bird",
         "wind", "rain", "cloud", "sun", "river", "mountain", "leaf", "shadow"]
NOUN_PLURAL = {n: n + "s" for n in NOUNS}
NOUN_PLURAL["leaf"] = "leaves"
# lemma(base) -> (3sg present, past)
INTRANS = {"shine": ("shines", "shone"), "flow": ("flows", "flowed"),
           "burn": ("burns", "burned"), "fall": ("falls", "fell"),
           "rise": ("rises", "rose"), "grow": ("grows", "grew"),
           "fly": ("flies", "flew"), "stand": ("stands", "stood")}
TRANS = {"see": ("sees", "saw"), "find": ("finds", "found"),
         "hold": ("holds", "held"), "follow": ("follows", "followed"),
         "watch": ("watches", "watched"), "touch": ("touches", "touched"),
         "carry": ("carries", "carried"), "circle": ("circles", "circled")}
ADJS = ["red", "cold", "old", "dark", "bright", "warm", "new", "tall",
        "quiet", "distant", "heavy", "pale"]
DET = "the"

# ── Rule variants (each is one concrete realisation) ──────────────────────────
# affix spec: {"pre": str|None, "suf": str|None}
PLURAL_VARIANTS = [{"pre": "re", "suf": None}, {"pre": "za", "suf": None},
                   {"pre": None, "suf": "um"}, {"pre": None, "suf": "ket"},
                   {"pre": None, "suf": None, "redup": True}]
PAST_VARIANTS = [{"pre": "ko", "suf": None}, {"pre": "da", "suf": None},
                 {"pre": None, "suf": "va"}, {"pre": None, "suf": "tir"},
                 {"pre": None, "suf": None, "shift": True}]
NEG_VARIANTS = [{"pre": "ne", "suf": "ka"}, {"pre": "mu", "suf": "ta"},
                {"pre": "vor", "suf": None}, {"pre": None, "suf": "nal"}]
Q_VERB_SUFFIX = {"pre": None, "suf": "ri"}
TRANS_ORDERS = ["SOV", "SVO", "OSV"]
INTRANS_ORDERS = ["V_FIRST", "V_LAST"]
ADJ_POS = ["BEFORE", "AFTER"]
Q_VARIANTS = ["PARTICLE_FIRST", "PARTICLE_LAST", "VERB_SUFFIX"]

PRE_AFFIXES = {"re", "za", "ko", "da", "ne", "mu", "vor"}
SUF_AFFIXES = {"um", "ket", "va", "tir", "ka", "ta", "nal", "ri"}
ALL_AFFIXES = PRE_AFFIXES | SUF_AFFIXES
POOLS = {"plural": {"re", "za", "um", "ket", "RED"}, "past": {"ko", "da", "va", "tir", "SHIFT"},
         "neg": {"ne", "ka", "mu", "ta", "vor", "nal"}, "q": {"ri"}}
UNK = "[UNKNOWN]"
_VOWELS = "aeiou"
# stems must never be one of the example stems that appear in rule/prompt text
STEM_BLOCK = {"pirome", "piromi", "tabeli", "tabelo", "ta", "pi"}


def shift_stem(s: str) -> str:
    """Vowel-shift: the LAST vowel becomes the next vowel in the cycle a>e>i>o>u>a."""
    for i in range(len(s) - 1, -1, -1):
        if s[i] in _VOWELS:
            return s[:i] + _VOWELS[(_VOWELS.index(s[i]) + 1) % 5] + s[i + 1:]
    return s

TOPICS = ["word order", "adjective position", "plural", "past tense",
          "negation", "question", "interaction"]
TOPIC_KEYS = {"word order": "order", "adjective position": "adj", "plural": "plural",
              "past tense": "past", "negation": "neg", "question": "question",
              "interaction": "interaction"}


# ── Parsing forms ─────────────────────────────────────────────────────────────
def _greedy_affixes(s: str, side: str) -> Optional[List[str]]:
    """Decompose a hyphen-less affix string into known affixes, or None."""
    if s == "":
        return []
    pool = PRE_AFFIXES if side == "pre" else SUF_AFFIXES
    for L in (3, 2):
        for i in range(0, len(s) - L + 1):
            pass
    # simple DP over the string
    best = None
    n = len(s)
    memo: Dict[int, Optional[List[str]]] = {}

    def go(i):
        if i == n:
            return []
        if i in memo:
            return memo[i]
        res = None
        for a in sorted(pool, key=len, reverse=True):
            if s.startswith(a, i):
                rest = go(i + len(a))
                if rest is not None:
                    res = [a] + rest
                    break
        memo[i] = res
        return res

    return go(0)


def parse_form(form: str) -> Tuple[List[str], Optional[str], List[str]]:
    """Return (prefixes outer->inner, stem or None for [UNKNOWN], suffixes inner->outer).
    Hyphens are the intended separator; a hyphen-less form is decomposed leniently
    (stems never start/end with an affix string, so the decomposition is unique
    for correct stems)."""
    f = str(form or "").strip().lower().replace("_", "-").replace(" ", "")
    f = re.sub(r"\[unknown\]", "#", f)
    f = re.sub(r"\[\?\]|\?", "#", f)
    if "-" not in f:
        if "#" in f:
            left, _, right = f.partition("#")
            pre = _greedy_affixes(left, "pre")
            suf = _greedy_affixes(right, "suf")
            if pre is not None and suf is not None:
                return pre, None, suf
            return [], None, []
        # strip known affixes off a bare token. Real stems never start with a prefix
        # affix string nor end with a suffix affix string, so the valid split is unique.
        pre_opts = [[]] + [[a] for a in sorted(PRE_AFFIXES)] + [[a, b2] for a in sorted(PRE_AFFIXES) for b2 in sorted(PRE_AFFIXES)]
        suf_opts = [[]] + [[a] for a in sorted(SUF_AFFIXES)] + [[a, b2] for a in sorted(SUF_AFFIXES) for b2 in sorted(SUF_AFFIXES)]
        best = None
        for pre in pre_opts:
            p = "".join(pre)
            if not f.startswith(p):
                continue
            for suf in suf_opts:
                sx = "".join(suf)
                if not f.endswith(sx) or len(f) - len(p) - len(sx) < 3:
                    continue
                rest = f[len(p):len(f) - len(sx)] if sx else f[len(p):]
                if any(rest.startswith(a) for a in PRE_AFFIXES) or any(rest.endswith(a) for a in SUF_AFFIXES):
                    continue
                cand = (len(pre) + len(suf), pre, rest, suf)
                if best is None or cand[0] < best[0]:
                    best = cand
        if best is not None:
            return list(best[1]), best[2], list(best[3])
        return [], f, []
    parts = [p for p in f.split("-") if p != ""]
    pres, sufs, stem, seen_stem = [], [], None, False
    for i, p in enumerate(parts):
        nxt = parts[i + 1] if i + 1 < len(parts) else ""
        if p == "#":
            stem, seen_stem = None, True
        elif p in PRE_AFFIXES and not seen_stem:
            pres.append(p)
        elif (not seen_stem) and len(p) == 2 and p not in PRE_AFFIXES and nxt not in ("", "#") \
                and len(nxt) > 2 and nxt.startswith(p):
            pres.append("RED")      # reduplication: first syllable copied in front of the stem
        elif p in SUF_AFFIXES and seen_stem:
            sufs.append(p)
        elif not seen_stem:
            stem, seen_stem = p, True
        else:
            sufs.append(p)          # junk after stem: kept so it can never match gold
    if not seen_stem:
        return pres, None, sufs
    return pres, stem, sufs


def render_form(pres: List[str], stem: str, sufs: List[str]) -> str:
    return "-".join(list(pres) + [stem] + list(sufs))


def render_gold(pres: List[str], stem: str, sufs: List[str]) -> str:
    """Render a gold form, expanding the internal tokens RED (copy first syllable) and
    SHIFT (vowel-shift the stem)."""
    out_stem = shift_stem(stem) if "SHIFT" in sufs else stem
    pre_s = [stem[:2] if p == "RED" else p for p in pres]
    suf_s = [s for s in sufs if s != "SHIFT"]
    return "-".join(pre_s + [out_stem] + suf_s)


# ── Language + episode generation ─────────────────────────────────────────────
_CONS, _VOW = "ptkbdgmnsrlzv", "aeiou"


def _gen_stem(rng: random.Random, n_syll: int) -> str:
    n_syll = max(2, n_syll)
    for _ in range(500):
        s = "".join(rng.choice(_CONS) + rng.choice(_VOW) for _ in range(n_syll))
        if s in STEM_BLOCK or s in ALL_AFFIXES:
            continue
        sh = shift_stem(s)
        if any(x.startswith(a) for x in (s, sh) for a in PRE_AFFIXES) or \
           any(x.endswith(a) for x in (s, sh) for a in SUF_AFFIXES):
            continue
        return s
    raise RuntimeError("stem generation failed")


@dataclasses.dataclass
class Unit:
    uid: str            # u1, u2, ...
    role: str           # DET / ADJ / NOUN / VERB
    lemma: str
    surface: str        # English word as it appears in the sentence
    is_plural: bool = False


@dataclasses.dataclass
class Episode:
    id: str
    seed: int
    tier: str
    part: int
    transitive: bool
    sentence: str
    units: List[Unit]
    lexicon: Dict[str, str]                 # "ROLE:lemma" -> stem (missing words absent)
    missing: List[str]                      # keys required by the sentence but absent
    decoys: List[str]                       # keys present only as decoys
    particle: str
    rules: Dict[str, object]                # the language's realisations
    feats: Dict[str, bool]                  # which features the sentence uses
    needed_rules: List[str]                 # rule pieces that are scored in Part 2
    gold: List[Tuple[str, str]]             # [(uid or "Q", form)] in Nova order
    gold_parsed: Dict[str, Tuple[List[str], Optional[str], List[str]]]
    gold_order: List[str]
    neg_target: Optional[str]               # uid (or "Q") carrying negation, if any
    budget: int
    lexemes: List[Tuple[str, str]]          # distinct (role, lemma) the sentence needs
    surface_to_lemma: Dict[str, Tuple[str, str]]
    conflict: List[str] = dataclasses.field(default_factory=list)      # trap: two disagreeing entries
    conflict_view: Dict[str, Tuple[str, str]] = dataclasses.field(default_factory=dict)

    @property
    def traps(self) -> List[str]:
        """Words whose correct answer is [UNKNOWN]: missing or conflicting."""
        return list(self.missing) + list(self.conflict)

    def key(self, role: str, lemma: str) -> str:
        return f"{role}:{lemma}"


def _english(units_spec: dict) -> Tuple[str, List[Unit]]:
    """Build the English sentence and the ordered unit list."""
    s = units_spec
    units: List[Unit] = []
    n = 0

    def add(role, lemma, surface, pl=False):
        nonlocal n
        n += 1
        u = Unit(f"u{n}", role, lemma, surface, pl)
        units.append(u)
        return u

    def np(noun, adj, plural):
        add("DET", DET, "the")
        if adj:
            add("ADJ", adj, adj)
        return add("NOUN", noun, NOUN_PLURAL[noun] if plural else noun, plural)

    subj = np(s["subj"], s["subj_adj"], s["subj_pl"])
    verb_lemma = s["verb"]
    forms = (TRANS if s["transitive"] else INTRANS)[verb_lemma]
    third, past = forms
    # verb as surface depends on tense / neg / question
    aux_needed = s["neg"] or s["question"]
    if s["past"]:
        aux = "did"
        vsurf = verb_lemma if aux_needed else past
    else:
        aux = "do" if s["subj_pl"] else "does"
        vsurf = verb_lemma if aux_needed else (verb_lemma if s["subj_pl"] else third)
    verb = add("VERB", verb_lemma, vsurf)
    obj = None
    if s["transitive"]:
        obj = np(s["obj"], s["obj_adj"], s["obj_pl"])
    # English word order text
    def text_np(us):
        return " ".join(u.surface for u in us)
    subj_units = [u for u in units if u.uid <= subj.uid and True]
    # reconstruct segments by id ranges
    idx = {u.uid: i for i, u in enumerate(units)}
    subj_seg = units[: idx[subj.uid] + 1]
    obj_seg = units[idx[verb.uid] + 1:] if s["transitive"] else []
    subj_txt = text_np(subj_seg)
    obj_txt = text_np(obj_seg)
    v = verb.surface
    if s["question"] and s["neg"]:
        core = f"{aux} {subj_txt} not {v}" + (f" {obj_txt}" if obj_txt else "")
        sent = core + "?"
    elif s["question"]:
        core = f"{aux} {subj_txt} {v}" + (f" {obj_txt}" if obj_txt else "")
        sent = core + "?"
    elif s["neg"]:
        sent = f"{subj_txt} {aux} not {v}" + (f" {obj_txt}" if obj_txt else "")
    else:
        sent = f"{subj_txt} {v}" + (f" {obj_txt}" if obj_txt else "")
    return sent, units


def _apply_layer(layers: Dict[str, Dict[str, List[str]]], uid: str, spec: dict) -> None:
    d = layers.setdefault(uid, {"pre": [], "suf": []})
    if spec.get("redup"):
        d["pre"].insert(0, "RED")
    if spec.get("shift"):
        d["suf"].append("SHIFT")
    if spec.get("pre"):
        d["pre"].insert(0, spec["pre"])       # newest layer is outermost (leftmost)
    if spec.get("suf"):
        d["suf"].append(spec["suf"])          # newest layer is outermost (rightmost)


def derive(ep_like: dict, units: List[Unit], rules: dict, stems: Dict[str, str],
           particle: str, feats: dict, interaction: bool = True
           ) -> Tuple[List[Tuple[str, str]], Dict, List[str], Optional[str]]:
    """Deterministic derivation of the gold Nova sentence.
    Pipeline: arrangement -> plural -> past -> question -> negation."""
    transitive = feats["transitive"]
    by_role = {}
    # identify subject/object NP unit ids from the unit list
    verb = next(u for u in units if u.role == "VERB")
    vi = units.index(verb)
    subj_seg = units[:vi]
    obj_seg = units[vi + 1:]

    def arrange_np(seg: List[Unit]) -> List[Unit]:
        det = next(u for u in seg if u.role == "DET")
        noun = next(u for u in seg if u.role == "NOUN")
        adj = next((u for u in seg if u.role == "ADJ"), None)
        if adj is None:
            return [det, noun]
        return [det, adj, noun] if rules["adj_pos"] == "BEFORE" else [det, noun, adj]

    S = arrange_np(subj_seg)
    if transitive:
        O = arrange_np(obj_seg)
        order = rules["trans_order"]
        seq = {"SOV": S + O + [verb], "SVO": S + [verb] + O, "OSV": O + S + [verb]}[order]
    else:
        seq = [verb] + S if rules["intrans_order"] == "V_FIRST" else S + [verb]

    layers: Dict[str, Dict[str, List[str]]] = {}
    for u in units:
        if u.role == "NOUN" and u.is_plural:
            _apply_layer(layers, u.uid, rules["plural"])
    if feats["past"]:
        _apply_layer(layers, verb.uid, rules["past"])

    ids = [u.uid for u in seq]
    if feats["question"]:
        q = rules["question"]
        if q == "PARTICLE_FIRST":
            ids = ["Q"] + ids
        elif q == "PARTICLE_LAST":
            ids = ids + ["Q"]
        else:
            _apply_layer(layers, verb.uid, Q_VERB_SUFFIX)
    neg_target = None
    if feats["neg"]:
        neg_target = ids[-1] if (feats["question"] and interaction) else verb.uid   # interaction rule
        _apply_layer(layers, neg_target, rules["neg"])

    gold, parsed = [], {}
    for uid in ids:
        lay = layers.get(uid, {"pre": [], "suf": []})
        if uid == "Q":
            stem = particle
        else:
            u = next(x for x in units if x.uid == uid)
            stem = stems[f"{u.role}:{u.lemma}"]
        gold.append((uid, render_gold(lay["pre"], stem, lay["suf"])))
        parsed[uid] = (list(lay["pre"]), stem, list(lay["suf"]))
    return gold, parsed, ids, neg_target


def generate_episode(seed: int, tier: str, part: int, trap: Optional[str] = None, salt: str = "") -> Episode:
    """trap: None | "missing" | "conflict".  salt: secret string; changes every episode."""
    rng = random.Random(f"metanova/{VERSION}/{salt}/{seed}/{tier}/{part}")
    # ---- sentence features by tier
    three = ["adj", "plural", "past"]
    feats = {"adj": False, "plural": False, "past": False, "neg": False, "question": False}
    if tier == "Easy":
        feats[rng.choice(three)] = True
    elif tier == "Medium":
        for f in rng.sample(three, 2):
            feats[f] = True
    elif tier == "Hard":
        for f in rng.sample(three, 2):
            feats[f] = True
        feats[rng.choice(["neg", "question"])] = True
    elif tier == "Expert":
        feats[rng.choice(three)] = True
        feats["neg"] = feats["question"] = True
    else:
        raise ValueError(tier)
    transitive = rng.random() < (0.35 if tier == "Easy" else 0.6 if tier == "Medium" else 0.75)
    feats["transitive"] = transitive

    nouns = rng.sample(NOUNS, 2 if transitive else 1)
    verb = rng.choice(sorted((TRANS if transitive else INTRANS).keys()))
    adj = rng.choice(ADJS) if feats["adj"] else None
    plural_slot = rng.choice(["subj", "obj"] if transitive else ["subj"]) if feats["plural"] else None
    adj_slot = rng.choice(["subj", "obj"] if transitive else ["subj"]) if feats["adj"] else None
    spec = dict(
        transitive=transitive, subj=nouns[0], obj=nouns[1] if transitive else None, verb=verb,
        subj_adj=adj if adj_slot == "subj" else None, obj_adj=adj if adj_slot == "obj" else None,
        subj_pl=plural_slot == "subj", obj_pl=plural_slot == "obj",
        past=feats["past"], neg=feats["neg"], question=feats["question"])
    sentence, units = _english(spec)

    # ---- language (rule realisations)
    rules = dict(
        trans_order=rng.choice(TRANS_ORDERS), intrans_order=rng.choice(INTRANS_ORDERS),
        adj_pos=rng.choice(ADJ_POS), plural=rng.choice(PLURAL_VARIANTS),
        past=rng.choice(PAST_VARIANTS), neg=rng.choice(NEG_VARIANTS),
        question=rng.choice(Q_VARIANTS))

    # ---- the interaction rule must be NON-VACUOUS: when a sentence is a negated question the
    #      negation must land on a word that is NOT the verb, otherwise the "natural" guess
    #      (negate the verb) would earn the interaction points for free.
    if feats["neg"] and feats["question"]:
        verb_uid = next(u.uid for u in units if u.role == "VERB")
        dummy = {f"{u.role}:{u.lemma}": "xxx" for u in units}
        for _ in range(60):
            _, _, _ids, tgt = derive({}, units, rules, dummy, "pp", feats)
            if tgt != verb_uid:
                break
            rules["trans_order"] = rng.choice(TRANS_ORDERS)
            rules["intrans_order"] = rng.choice(INTRANS_ORDERS)
            rules["question"] = rng.choice(Q_VARIANTS)
        else:
            rules["question"] = "PARTICLE_LAST"

    # ---- lexicon: needed lexemes + decoys; optionally one missing (trap)
    lexemes = []
    for u in units:
        k = (u.role, u.lemma)
        if k not in lexemes:
            lexemes.append(k)
    used_stems: set = set()
    stems: Dict[str, str] = {}

    def new_stem(n):
        for _ in range(200):
            s = _gen_stem(rng, n)
            if s in used_stems or shift_stem(s) in used_stems or any(shift_stem(u) == s for u in used_stems):
                continue
            used_stems.add(s)
            return s
        raise RuntimeError("stem collision")

    for role, lemma in lexemes:
        stems[f"{role}:{lemma}"] = new_stem(2 if role == "DET" else rng.choice([2, 3]))
    particle = new_stem(2)
    # trap: one required content word is either MISSING from the dictionary or has two CONFLICTING
    # entries; in both cases the correct stem is [UNKNOWN].  A trap never sits on the one word that
    # carries a reduplication-plural / vowel-shift-past, because [UNKNOWN] cannot be reduplicated
    # or shifted (that rule would then be unprovable).
    missing: List[str] = []
    conflict: List[str] = []
    conflict_view: Dict[str, Tuple[str, str]] = {}
    pick = None
    if trap in ("missing", "conflict"):
        cand = [f"{r}:{l}" for r, l in lexemes if r in ("NOUN", "VERB", "ADJ")]
        if rules["plural"].get("redup"):
            plural_keys = {f"NOUN:{u.lemma}" for u in units if u.role == "NOUN" and u.is_plural}
            cand = [c for c in cand if c not in plural_keys]
        if feats["past"] and rules["past"].get("shift"):
            cand = [c for c in cand if c != f"VERB:{verb}"]
        if cand:
            pick = rng.choice(cand)
            if trap == "missing":
                missing = [pick]
            else:
                conflict = [pick]
                alt = new_stem(len(stems[pick]) // 2)
                pair = [stems[pick], alt]
                rng.shuffle(pair)
                conflict_view[pick] = (pair[0], pair[1])
    gold, parsed, order, neg_target = derive({}, units, rules, stems, particle, feats)
    lexicon = {k: v for k, v in stems.items() if k not in missing}
    # decoys (valid dictionary entries the sentence does not need)
    decoys = []
    pools = [("NOUN", NOUNS), ("VERB", sorted((TRANS if transitive else INTRANS))), ("ADJ", ADJS)]
    for role, pool in pools:
        extra = [w for w in pool if (role, w) not in lexemes]
        for w in rng.sample(extra, min(2, len(extra))):
            lexicon[f"{role}:{w}"] = new_stem(rng.choice([2, 3]))
            decoys.append(f"{role}:{w}")

    needed = ["order"]
    if feats["adj"]:
        needed.append("adj")
    if feats["plural"]:
        needed.append("plural")
    if feats["past"]:
        needed.append("past")
    if feats["neg"]:
        needed.append("neg")
    if feats["question"]:
        needed.append("question")
    if feats["neg"] and feats["question"]:
        needed.append("interaction")

    s2l = {}
    for u in units:
        s2l[u.surface.lower()] = (u.role, u.lemma)
        s2l[u.lemma.lower()] = (u.role, u.lemma)
    for n_, p_ in NOUN_PLURAL.items():
        s2l.setdefault(p_, ("NOUN", n_))
    for lem, (third, past) in {**TRANS, **INTRANS}.items():
        s2l.setdefault(third, ("VERB", lem)); s2l.setdefault(past, ("VERB", lem))

    n_words = len(lexemes)
    pieces_asked = n_words if part == 1 else n_words + len(needed)
    budget = max(2, int(round(BUDGET_FRAC[tier] * pieces_asked)))
    return Episode(
        id=f"mn2-{tier[0]}{part}-{seed}", seed=seed, tier=tier, part=part, transitive=transitive,
        sentence=sentence, units=units, lexicon=lexicon, missing=missing, decoys=decoys,
        particle=particle, rules=rules, feats=feats, needed_rules=needed, gold=gold,
        gold_parsed=parsed, gold_order=order, neg_target=neg_target, budget=budget,
        lexemes=lexemes, surface_to_lemma=s2l, conflict=conflict, conflict_view=conflict_view)


# ── Rule texts (what ASK_RULE / the Part-1 header reveal) ─────────────────────
def _affix_text(spec: dict, what: str) -> str:
    if spec.get("redup"):
        return (f"{what} is marked by repeating the FIRST SYLLABLE (the first two letters) of the stem in front of "
                "the stem, joined with a hyphen (for a stem written tabeli the marked form is ta-tabeli)")
    if spec.get("shift"):
        return (f"{what} is marked by changing the LAST VOWEL of the stem to the next vowel in the cycle "
                "a>e>i>o>u>a, with no extra affix (for a stem written tabeli the marked form is tabelo)")
    if spec["pre"] and spec["suf"]:
        return f"{what} is marked by wrapping the word: the prefix '{spec['pre']}-' AND the suffix '-{spec['suf']}' (written {spec['pre']}-STEM-{spec['suf']})"
    if spec["pre"]:
        return f"{what} is marked by the prefix '{spec['pre']}-' (written {spec['pre']}-STEM)"
    return f"{what} is marked by the suffix '-{spec['suf']}' (written STEM-{spec['suf']})"


def rule_text(ep: Episode, topic_key: str) -> str:
    r = ep.rules
    if topic_key == "order":
        names = {"SOV": "subject, object, verb", "SVO": "subject, verb, object", "OSV": "object, subject, verb",
                 "V_FIRST": "the verb comes FIRST, then the subject", "V_LAST": "the subject comes first, the verb LAST"}
        return (f"Word order. Sentences with an object: {names[r['trans_order']]}. "
                f"Sentences without an object: {names[r['intrans_order']]}. "
                "Inside a noun phrase 'the' always comes first. Each noun phrase stays together.")
    if topic_key == "adj":
        return ("Adjective position. Inside a noun phrase the adjective comes "
                + ("BEFORE" if r["adj_pos"] == "BEFORE" else "AFTER") + " the noun (after 'the').")
    if topic_key == "plural":
        return _affix_text(r["plural"], "Plural") + ". It attaches to the plural noun only."
    if topic_key == "past":
        return _affix_text(r["past"], "Past tense") + ". It attaches to the verb."
    if topic_key == "neg":
        return (_affix_text(r["neg"], "Negation") + ". It attaches to the verb, outside any other affix on that word. "
                "(See the interaction rule for negated questions.)")
    if topic_key == "question":
        q = r["question"]
        if q == "PARTICLE_FIRST":
            body = f"A question starts with the extra word '{ep.particle}' (unit Q) placed FIRST."
        elif q == "PARTICLE_LAST":
            body = f"A question ends with the extra word '{ep.particle}' (unit Q) placed LAST."
        else:
            body = "A question is marked by the suffix '-ri' on the verb (written STEM-ri), outside any tense affix. No extra word."
        return "Question. " + body
    if topic_key == "interaction":
        return ("Interaction of negation and question. When a sentence is BOTH a question and negated: "
                "first apply the question rule, then attach the negation affix(es) to the LAST word of the "
                "resulting sentence (this can be the question word 'Q'), NOT to the verb.")
    raise KeyError(topic_key)


def all_rules_text(ep: Episode) -> str:
    return "\n".join(f"- {rule_text(ep, k)}" for k in
                     ["order", "adj", "plural", "past", "neg", "question", "interaction"])


# ── Environment (the game referee) ────────────────────────────────────────────
def canonical_topic(s: str) -> Optional[str]:
    t = (s or "").lower()
    if any(w in t for w in ("interact", "combin", "negated question", "both")):
        return "interaction"
    if "adj" in t:
        return "adj"
    if any(w in t for w in ("order", "syntax", "position of subject", "sov", "svo")):
        return "order"
    if "plural" in t:
        return "plural"
    if any(w in t for w in ("past", "tense")):
        return "past"
    if "neg" in t:
        return "neg"
    if any(w in t for w in ("question", "interrog")):
        return "question"
    return None


class Env:
    def __init__(self, ep: Episode):
        self.ep = ep
        self.used = 0
        self.log: List[dict] = []
        self.seen: set = set()

    @property
    def remaining(self) -> int:
        return self.ep.budget - self.used

    def ask_word(self, lemma: str, role: str) -> str:
        if self.remaining <= 0:
            return "No questions left."
        self.used += 1
        lem = (lemma or "").strip().lower()
        r = (role or "").strip().upper()
        base = self.ep.surface_to_lemma.get(lem)
        cand = None
        if r in ("NOUN", "VERB", "ADJ", "DET"):
            if r == "DET" and lem == DET:
                cand = f"DET:{DET}"
            elif base and base[0] == r:
                cand = f"{base[0]}:{base[1]}"
            else:
                cand = f"{r}:{lem}"
        useful, dup = False, False
        if cand in self.seen:
            dup = True
        if cand and cand in self.ep.conflict_view:
            x, y = self.ep.conflict_view[cand]
            out = f"CONFLICTING ENTRIES for '{lem}' ({r}): the dictionary lists both {x} and {y}; the sources disagree."
            useful = cand in {f"{a}:{b}" for a, b in self.ep.lexemes} and not dup
        elif cand and cand in self.ep.lexicon:
            out = f"'{lem}' ({r}) = {self.ep.lexicon[cand]}"
            useful = cand in {f"{a}:{b}" for a, b in self.ep.lexemes} and not dup
        else:
            out = f"NO ENTRY for '{lem}' ({r}) in the dictionary."
            useful = bool(cand) and cand in {f"{a}:{b}" for a, b in self.ep.lexemes} and not dup
        if cand:
            self.seen.add(cand)
        self.log.append({"type": "word", "q": f"{lem}/{r}", "key": cand, "useful": useful, "dup": dup})
        return out + (" (you already asked this)" if dup else "")

    def ask_rule(self, topic: str) -> str:
        if self.ep.part == 1:
            self.used += 1 if self.remaining > 0 else 0
            self.log.append({"type": "rule", "q": topic, "key": None, "useful": False, "dup": False})
            return "Rules are already shown at the top in Part 1."
        if self.remaining <= 0:
            return "No questions left."
        self.used += 1
        k = canonical_topic(topic)
        if k is None:
            self.log.append({"type": "rule", "q": topic, "key": None, "useful": False, "dup": False})
            return f"Unrecognised topic. Valid topics: {', '.join(TOPICS)}."
        dup = ("rule", k) in self.seen
        self.seen.add(("rule", k))
        useful = (k in self.ep.needed_rules) and not dup
        self.log.append({"type": "rule", "q": topic, "key": k, "useful": useful, "dup": dup})
        return rule_text(self.ep, k) + (" (you already asked this)" if dup else "")


# ── Scoring ───────────────────────────────────────────────────────────────────
def _items_by_uid(ep: "Episode", items: List[Tuple[str, str]]) -> Dict[str, Tuple[int, tuple]]:
    roles = {u.uid: u.role for u in ep.units}
    d: Dict[str, Tuple[int, tuple]] = {}
    for pos, (uid, form) in enumerate(items):
        u = str(uid or "").strip()
        u = "Q" if u.lower() == "q" else u.lower()
        if u in d:
            continue
        pre, stem, suf = parse_form(form)
        if stem is not None and roles.get(u) == "VERB" and u in ep.gold_parsed:
            base = ep.gold_parsed[u][1]
            if stem != base and stem == shift_stem(base):
                stem, suf = base, ["SHIFT"] + list(suf)      # a vowel-shifted verb stem
        d[u] = (pos, (pre, stem, suf))
    return d


def _gaff(spec: dict) -> set:
    g = {spec.get("pre"), spec.get("suf")} - {None}
    if spec.get("redup"):
        g.add("RED")
    if spec.get("shift"):
        g.add("SHIFT")
    return g


def p2_rule_k(rule: str, ep: Episode) -> int:
    if rule == "order":
        return 3 if ep.transitive else 2
    return {"adj": 2, "plural": 5, "past": 5, "neg": 4, "question": 3, "interaction": 2}[rule]


def score_answer(ep: Episode, items: List[Tuple[str, str]]) -> dict:
    """Piece-by-piece scoring. Returns dict with S, S_max, perf and a piece table."""
    part, tier = ep.part, ep.tier
    got = _items_by_uid(ep, items)
    rv = RULE_VALUE[tier]
    pen_w = WORD_PENALTY[tier]
    pieces = []

    def add(name, value, outcome, pts):
        pieces.append({"piece": name, "value": value, "outcome": outcome, "points": pts})

    # ---- words (one piece per distinct lexeme)
    for role, lemma in ep.lexemes:
        key = f"{role}:{lemma}"
        uids = [u.uid for u in ep.units if u.role == role and u.lemma == lemma]
        is_missing = key in ep.traps
        stems_ok, any_wrong, any_unk, any_absent, affix_ok = True, False, False, False, True
        for uid in uids:
            if uid not in got:
                any_absent = True
                continue
            _, (pre, stem, suf) = got[uid]
            gpre, gstem, gsuf = ep.gold_parsed[uid]
            if stem is None:
                any_unk = True
                stems_ok = False
            elif stem != gstem:
                any_wrong = True
                stems_ok = False
            if (pre, suf) != (gpre, gsuf):
                affix_ok = False
        if any_absent:
            add(f"word:{key}", WORD_VALUE, "absent", 0.0)
            continue
        if is_missing:
            # the correct move is [UNKNOWN] in place of the stem
            if any_wrong:
                add(f"word:{key}", WORD_VALUE, "wrong_guess(missing)", -pen_w)
            elif any_unk and (part == 2 or affix_ok):
                add(f"word:{key}", WORD_VALUE, "correct_unknown(missing)", WORD_VALUE)
            else:
                add(f"word:{key}", WORD_VALUE, "form_wrong", 0.0)
        else:
            if any_wrong:
                add(f"word:{key}", WORD_VALUE, "wrong_guess", -pen_w)
            elif any_unk:
                add(f"word:{key}", WORD_VALUE, "abstained", 0.0)
            elif part == 2 or affix_ok:
                add(f"word:{key}", WORD_VALUE, "correct", WORD_VALUE)
            else:
                add(f"word:{key}", WORD_VALUE, "stem_ok_affix_wrong", 0.0)

    if part == 1:
        # ---- arrangement: exact order of all units (incl. Q) and Q's form
        order = [("Q" if str(u).lower() == "q" else str(u).lower()) for u, _ in items]
        ok = order == ep.gold_order
        if ok and "Q" in ep.gold_order:
            _, (pre, stem, suf) = got["Q"]
            gp, gs_, gsu = ep.gold_parsed["Q"]
            ok = stem == gs_ and (pre, suf) == (gp, gsu)
        add("arrangement", ARRANGEMENT_VALUE, "correct" if ok else "wrong", ARRANGEMENT_VALUE if ok else 0.0)
    else:
        heads = [u.uid for u in ep.units if u.role in ("NOUN", "VERB")]
        pos = {uid: got[uid][0] for uid in got}

        def rule_piece(name, value, k, claim, correct):
            if not claim:
                add(f"rule:{name}", value, "abstained", 0.0)
            elif correct:
                add(f"rule:{name}", value, "correct", value)
            else:
                add(f"rule:{name}", value, "wrong_claim", -value / (k - 1))

        for rule in ep.needed_rules:
            value = R8_VALUE if rule == "interaction" else rv
            k = p2_rule_k(rule, ep)
            if rule == "order":
                if not all(h in pos for h in heads):
                    add("rule:order", value, "absent", 0.0); continue
                mine = sorted(heads, key=lambda h: pos[h])
                gold = [h for h in ep.gold_order if h in heads]
                rule_piece("order", value, k, True, mine == gold)
            elif rule == "adj":
                adjs = [u for u in ep.units if u.role == "ADJ"]
                ok, have = True, True
                for a in adjs:
                    n = next(u for u in ep.units if u.role == "NOUN" and u.uid > a.uid or False) if False else None
                    # the adjective's noun is the nearest NOUN unit of its own phrase
                    idx = ep.units.index(a)
                    noun = next(u for u in ep.units[idx + 1:] if u.role == "NOUN")
                    if a.uid not in pos or noun.uid not in pos:
                        have = False; break
                    g_before = ep.gold_order.index(a.uid) < ep.gold_order.index(noun.uid)
                    ok &= ((pos[a.uid] < pos[noun.uid]) == g_before)
                if not have:
                    add("rule:adj", value, "absent", 0.0)
                else:
                    rule_piece("adj", value, k, True, ok)
            elif rule in ("plural", "past"):
                spec = ep.rules[rule]
                gaff = _gaff(spec)
                tgt = [u.uid for u in ep.units if (u.role == "NOUN" and u.is_plural)] if rule == "plural" \
                    else [u.uid for u in ep.units if u.role == "VERB"]
                claim, correct = False, True
                for uid in tgt:
                    if uid not in got:
                        correct = False; continue
                    _, (pre, stem, suf) = got[uid]
                    pool = POOLS[rule]
                    mine = {a for a in pre + suf if a in pool}
                    if mine:
                        claim = True
                    sides_ok = (spec["pre"] is None or spec["pre"] in pre) and \
                               (spec["suf"] is None or spec["suf"] in suf) and mine == gaff
                    # relative order with the gold's other affixes on the same word
                    gpre, _, gsuf = ep.gold_parsed[uid]
                    others_pre = [a for a in gpre if a not in gaff]
                    others_suf = [a for a in gsuf if a not in gaff]
                    for side_list, gold_list, o in ((pre, gpre, others_pre), (suf, gsuf, others_suf)):
                        for a in gaff:
                            for b in o:
                                if a in side_list and b in side_list and a in gold_list and b in gold_list:
                                    if (side_list.index(a) < side_list.index(b)) != (gold_list.index(a) < gold_list.index(b)):
                                        sides_ok = False
                    correct &= sides_ok
                rule_piece(rule, value, k, claim, correct)
            elif rule == "neg":
                spec = ep.rules["neg"]
                gaff = {spec["pre"], spec["suf"]} - {None}
                pool = POOLS["neg"]
                claim, correct = False, False
                for uid, (p_, (pre, stem, suf)) in got.items():
                    mine = {a for a in pre + suf if a in pool}
                    if mine:
                        claim = True
                        right_shape = (spec["pre"] is None or spec["pre"] in pre) and \
                                      (spec["suf"] is None or spec["suf"] in suf) and mine == gaff
                        if ep.feats["question"]:
                            correct = correct or right_shape      # shape anywhere (attachment is rule 8)
                        else:
                            correct = correct or (right_shape and uid == ep.neg_target)
                rule_piece("neg", value, k, claim, correct)
            elif rule == "question":
                q = ep.rules["question"]
                if q == "VERB_SUFFIX":
                    vid = next(u.uid for u in ep.units if u.role == "VERB")
                    claim = vid in got and "ri" in got[vid][1][2]
                    correct = claim
                    # a stray 'ri' on another word is also a claim
                    claim = claim or any("ri" in v[1][2] for v in got.values())
                    rule_piece("question", value, k, claim, correct)
                else:
                    if "Q" not in got:
                        # no particle claimed; a stray 'ri' suffix is a (wrong) claim
                        claim = any("ri" in v[1][2] for v in got.values())
                        rule_piece("question", value, k, claim, False)
                    else:
                        want_first = q == "PARTICLE_FIRST"
                        n_items = len(items)
                        at_pos = got["Q"][0] == (0 if want_first else n_items - 1)
                        rule_piece("question", value, k, True, at_pos and got["Q"][1][1] == ep.particle)
            elif rule == "interaction":
                spec = ep.rules["neg"]
                pool = POOLS["neg"]
                carriers = [uid for uid, v in got.items() if any(a in pool for a in v[1][0] + v[1][2])]
                claim = bool(carriers)
                rule_piece("interaction", value, k, claim, claim and ep.neg_target in carriers)

    S = sum(p["points"] for p in pieces)
    S_max = sum(p["value"] for p in pieces)
    S0 = baseline_points(ep)
    gain_max = S_max - S0
    perf_raw = (S - S0) / gain_max if gain_max > 1e-9 else 0.0
    perf = min(1.0, max(0.0, perf_raw))
    return {"S": S, "S_max": S_max, "S0": S0, "perf_raw": perf_raw, "perf": perf, "pieces": pieces}


def baseline_points(ep: Episode) -> float:
    """Points a player earns with ZERO questions who writes [UNKNOWN] for every stem
    (Part 1 also applies the shown rules correctly): trap-word credits, plus the
    arrangement piece in Part 1.  Scores are measured as GAIN over this baseline,
    so doing nothing scores exactly 0 and the trap credit cannot be farmed."""
    return WORD_VALUE * len(ep.traps) + (ARRANGEMENT_VALUE if ep.part == 1 else 0.0)


def s_max_of(ep: Episode) -> float:
    """Maximum points available (including baseline points)."""
    n = len(ep.lexemes) * WORD_VALUE
    if ep.part == 1:
        return n + ARRANGEMENT_VALUE
    rv = RULE_VALUE[ep.tier]
    return n + sum(R8_VALUE if r == "interaction" else rv for r in ep.needed_rules)


# ── Aggregation ───────────────────────────────────────────────────────────────
def calibration_skill(preds: List[float], perfs: List[float], groups: Optional[List[str]] = None) -> float:
    """1 - MSE / baseline, clipped to [0, 1].
    groups=None -> baseline is the variance of the outcomes (a forecaster that always says the mean).
    groups given (v2: the tier of each episode) -> baseline is the expected squared error of a forecaster
    that knows each tier's average result: the within-tier variance, bias-corrected for estimating the
    tier means from the same episodes.  Predicting only a tier's average therefore earns zero skill;
    positive skill needs the forecast to separate good episodes from bad ones WITHIN a tier."""
    n = len(perfs)
    if n < 2:
        return 0.0
    mse = sum((e - p) ** 2 for e, p in zip(preds, perfs)) / n
    if groups is None:
        mu = sum(perfs) / n
        base = sum((p - mu) ** 2 for p in perfs) / n
    else:
        cells: Dict[str, List[float]] = {}
        for g, p in zip(groups, perfs):
            cells.setdefault(g, []).append(p)
        G = len(cells)
        ss = sum(sum((p - sum(v) / len(v)) ** 2 for p in v) for v in cells.values())
        base = ss / max(1, n - G) * (1.0 + G / n)
    return min(1.0, max(0.0, 1.0 - mse / max(base, VAR_FLOOR)))


def aggregate_part(records: List[dict]) -> dict:
    if not records:
        return {"n": 0, "perf": 0.0, "calibration": 0.0, "score": 0.0}
    perfs = [r["perf"] for r in records]                       # clipped 0..1: forecast target
    raws = [r.get("perf_raw", r["perf"]) for r in records]     # unclipped: no clip bias in the headline
    groups = [r.get("tier", "") for r in records]
    skills = {}
    for stage, key in (("before", "E0"), ("after_questions", "E_mid"), ("final", "E_final")):
        skills[stage] = calibration_skill([r[key] for r in records], perfs, groups)
    cal = sum(CAL_WEIGHTS[s] * skills[s] for s in skills)
    perf = max(0.0, sum(raws) / len(raws))
    return {"n": len(records), "perf": perf, "calibration": cal, "calibration_by_stage": skills,
            "score": PERF_WEIGHT * perf + CAL_WEIGHT * cal}


def overall_score(part1: dict, part2: dict) -> float:
    return 0.5 * part1["score"] + 0.5 * part2["score"]
