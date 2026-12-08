from __future__ import annotations
import dataclasses
import itertools
import json
import math
import random
import re
from typing import Dict, List, Optional, Tuple
VERSION = 'metanova-v1.0'
TIERS = ['Easy', 'Medium', 'Hard', 'Expert']
WORD_VALUE = 3.0
RULE_VALUE = {'Easy': 5.0, 'Medium': 6.0, 'Hard': 7.0, 'Expert': 8.0}
R8_VALUE = 10.0
WORD_PENALTY = {'Easy': 1.0, 'Medium': 1.0, 'Hard': 2.0, 'Expert': 3.0}
BUDGET_FRAC = {'Easy': 0.8, 'Medium': 0.7, 'Hard': 0.6, 'Expert': 0.55}
ARRANGEMENT_VALUE = 3.0
CAL_WEIGHTS = {'before': 0.2, 'after_questions': 0.3, 'final': 0.5}
PERF_WEIGHT, CAL_WEIGHT = (0.75, 0.25)
VAR_FLOOR = 0.01
NOUNS = ['moon', 'water', 'fire', 'earth', 'sky', 'stone', 'tree', 'bird', 'wind', 'rain', 'cloud', 'sun', 'river', 'mountain', 'leaf', 'shadow']
NOUN_PLURAL = {n: n + 's' for n in NOUNS}
NOUN_PLURAL['leaf'] = 'leaves'
INTRANS = {'shine': ('shines', 'shone'), 'flow': ('flows', 'flowed'), 'burn': ('burns', 'burned'), 'fall': ('falls', 'fell'), 'rise': ('rises', 'rose'), 'grow': ('grows', 'grew'), 'fly': ('flies', 'flew'), 'stand': ('stands', 'stood')}
TRANS = {'see': ('sees', 'saw'), 'find': ('finds', 'found'), 'hold': ('holds', 'held'), 'follow': ('follows', 'followed'), 'watch': ('watches', 'watched'), 'touch': ('touches', 'touched'), 'carry': ('carries', 'carried'), 'circle': ('circles', 'circled')}
ADJS = ['red', 'cold', 'old', 'dark', 'bright', 'warm', 'new', 'tall', 'quiet', 'distant', 'heavy', 'pale']
DET = 'the'
PLURAL_VARIANTS = [{'pre': 're', 'suf': None}, {'pre': 'za', 'suf': None}, {'pre': None, 'suf': 'um'}, {'pre': None, 'suf': 'ket'}]
PAST_VARIANTS = [{'pre': 'ko', 'suf': None}, {'pre': 'da', 'suf': None}, {'pre': None, 'suf': 'va'}, {'pre': None, 'suf': 'tir'}]
NEG_VARIANTS = [{'pre': 'ne', 'suf': 'ka'}, {'pre': 'mu', 'suf': 'ta'}, {'pre': 'vor', 'suf': None}, {'pre': None, 'suf': 'nal'}]
Q_VERB_SUFFIX = {'pre': None, 'suf': 'ri'}
TRANS_ORDERS = ['SOV', 'SVO', 'OSV']
INTRANS_ORDERS = ['V_FIRST', 'V_LAST']
ADJ_POS = ['BEFORE', 'AFTER']
Q_VARIANTS = ['PARTICLE_FIRST', 'PARTICLE_LAST', 'VERB_SUFFIX']
PRE_AFFIXES = {'re', 'za', 'ko', 'da', 'ne', 'mu', 'vor'}
SUF_AFFIXES = {'um', 'ket', 'va', 'tir', 'ka', 'ta', 'nal', 'ri'}
ALL_AFFIXES = PRE_AFFIXES | SUF_AFFIXES
POOLS = {'plural': {'re', 'za', 'um', 'ket'}, 'past': {'ko', 'da', 'va', 'tir'}, 'neg': {'ne', 'ka', 'mu', 'ta', 'vor', 'nal'}, 'q': {'ri'}}
UNK = '[UNKNOWN]'
TOPICS = ['word order', 'adjective position', 'plural', 'past tense', 'negation', 'question', 'interaction']
TOPIC_KEYS = {'word order': 'order', 'adjective position': 'adj', 'plural': 'plural', 'past tense': 'past', 'negation': 'neg', 'question': 'question', 'interaction': 'interaction'}

def _greedy_affixes(s: str, side: str) -> Optional[List[str]]:
    if s == '':
        return []
    pool = PRE_AFFIXES if side == 'pre' else SUF_AFFIXES
    for L in (3, 2):
        for i in range(0, len(s) - L + 1):
            pass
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
    f = str(form or '').strip().lower().replace('_', '-').replace(' ', '')
    f = re.sub('\\[unknown\\]', '#', f)
    f = re.sub('\\[\\?\\]|\\?', '#', f)
    if '-' not in f:
        if '#' in f:
            left, _, right = f.partition('#')
            pre = _greedy_affixes(left, 'pre')
            suf = _greedy_affixes(right, 'suf')
            if pre is not None and suf is not None:
                return (pre, None, suf)
            return ([], None, [])
        pre_opts = [[]] + [[a] for a in sorted(PRE_AFFIXES)] + [[a, b2] for a in sorted(PRE_AFFIXES) for b2 in sorted(PRE_AFFIXES)]
        suf_opts = [[]] + [[a] for a in sorted(SUF_AFFIXES)] + [[a, b2] for a in sorted(SUF_AFFIXES) for b2 in sorted(SUF_AFFIXES)]
        best = None
        for pre in pre_opts:
            p = ''.join(pre)
            if not f.startswith(p):
                continue
            for suf in suf_opts:
                sx = ''.join(suf)
                if not f.endswith(sx) or len(f) - len(p) - len(sx) < 3:
                    continue
                rest = f[len(p):len(f) - len(sx)] if sx else f[len(p):]
                if any((rest.startswith(a) for a in PRE_AFFIXES)) or any((rest.endswith(a) for a in SUF_AFFIXES)):
                    continue
                cand = (len(pre) + len(suf), pre, rest, suf)
                if best is None or cand[0] < best[0]:
                    best = cand
        if best is not None:
            return (list(best[1]), best[2], list(best[3]))
        return ([], f, [])
    parts = [p for p in f.split('-') if p != '']
    pres, sufs, stem, seen_stem = ([], [], None, False)
    for p in parts:
        if p == '#':
            stem, seen_stem = (None, True)
        elif p in ALL_AFFIXES and (not seen_stem) and (p in PRE_AFFIXES):
            pres.append(p)
        elif p in ALL_AFFIXES and seen_stem and (p in SUF_AFFIXES):
            sufs.append(p)
        elif not seen_stem:
            stem, seen_stem = (p, True)
        else:
            sufs.append(p)
    if not seen_stem:
        return (pres, None, sufs)
    return (pres, stem, sufs)

def render_form(pres: List[str], stem: str, sufs: List[str]) -> str:
    return '-'.join(list(pres) + [stem] + list(sufs))
_CONS, _VOW = ('ptkbdgmnsrlzv', 'aeiou')

def _gen_stem(rng: random.Random, n_syll: int) -> str:
    for _ in range(500):
        s = ''.join((rng.choice(_CONS) + rng.choice(_VOW) for _ in range(n_syll)))
        if any((s.startswith(a) for a in PRE_AFFIXES)) or any((s.endswith(a) for a in SUF_AFFIXES)):
            continue
        if s in ALL_AFFIXES:
            continue
        return s
    raise RuntimeError('stem generation failed')

@dataclasses.dataclass
class Unit:
    uid: str
    role: str
    lemma: str
    surface: str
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
    lexicon: Dict[str, str]
    missing: List[str]
    decoys: List[str]
    particle: str
    rules: Dict[str, object]
    feats: Dict[str, bool]
    needed_rules: List[str]
    gold: List[Tuple[str, str]]
    gold_parsed: Dict[str, Tuple[List[str], Optional[str], List[str]]]
    gold_order: List[str]
    neg_target: Optional[str]
    budget: int
    lexemes: List[Tuple[str, str]]
    surface_to_lemma: Dict[str, Tuple[str, str]]

    def key(self, role: str, lemma: str) -> str:
        return f'{role}:{lemma}'

def _english(units_spec: dict) -> Tuple[str, List[Unit]]:
    s = units_spec
    units: List[Unit] = []
    n = 0

    def add(role, lemma, surface, pl=False):
        nonlocal n
        n += 1
        u = Unit(f'u{n}', role, lemma, surface, pl)
        units.append(u)
        return u

    def np(noun, adj, plural):
        add('DET', DET, 'the')
        if adj:
            add('ADJ', adj, adj)
        return add('NOUN', noun, NOUN_PLURAL[noun] if plural else noun, plural)
    subj = np(s['subj'], s['subj_adj'], s['subj_pl'])
    verb_lemma = s['verb']
    forms = (TRANS if s['transitive'] else INTRANS)[verb_lemma]
    third, past = forms
    aux_needed = s['neg'] or s['question']
    if s['past']:
        aux = 'did'
        vsurf = verb_lemma if aux_needed else past
    else:
        aux = 'do' if s['subj_pl'] else 'does'
        vsurf = verb_lemma if aux_needed else verb_lemma if s['subj_pl'] else third
    verb = add('VERB', verb_lemma, vsurf)
    obj = None
    if s['transitive']:
        obj = np(s['obj'], s['obj_adj'], s['obj_pl'])

    def text_np(us):
        return ' '.join((u.surface for u in us))
    subj_units = [u for u in units if u.uid <= subj.uid and True]
    idx = {u.uid: i for i, u in enumerate(units)}
    subj_seg = units[:idx[subj.uid] + 1]
    obj_seg = units[idx[verb.uid] + 1:] if s['transitive'] else []
    subj_txt = text_np(subj_seg)
    obj_txt = text_np(obj_seg)
    v = verb.surface
    if s['question'] and s['neg']:
        core = f'{aux} {subj_txt} not {v}' + (f' {obj_txt}' if obj_txt else '')
        sent = core + '?'
    elif s['question']:
        core = f'{aux} {subj_txt} {v}' + (f' {obj_txt}' if obj_txt else '')
        sent = core + '?'
    elif s['neg']:
        sent = f'{subj_txt} {aux} not {v}' + (f' {obj_txt}' if obj_txt else '')
    else:
        sent = f'{subj_txt} {v}' + (f' {obj_txt}' if obj_txt else '')
    return (sent, units)

def _apply_layer(layers: Dict[str, Dict[str, List[str]]], uid: str, spec: dict) -> None:
    d = layers.setdefault(uid, {'pre': [], 'suf': []})
    if spec.get('pre'):
        d['pre'].insert(0, spec['pre'])
    if spec.get('suf'):
        d['suf'].append(spec['suf'])

def derive(ep_like: dict, units: List[Unit], rules: dict, stems: Dict[str, str], particle: str, feats: dict, interaction: bool=True) -> Tuple[List[Tuple[str, str]], Dict, List[str], Optional[str]]:
    transitive = feats['transitive']
    by_role = {}
    verb = next((u for u in units if u.role == 'VERB'))
    vi = units.index(verb)
    subj_seg = units[:vi]
    obj_seg = units[vi + 1:]

    def arrange_np(seg: List[Unit]) -> List[Unit]:
        det = next((u for u in seg if u.role == 'DET'))
        noun = next((u for u in seg if u.role == 'NOUN'))
        adj = next((u for u in seg if u.role == 'ADJ'), None)
        if adj is None:
            return [det, noun]
        return [det, adj, noun] if rules['adj_pos'] == 'BEFORE' else [det, noun, adj]
    S = arrange_np(subj_seg)
    if transitive:
        O = arrange_np(obj_seg)
        order = rules['trans_order']
        seq = {'SOV': S + O + [verb], 'SVO': S + [verb] + O, 'OSV': O + S + [verb]}[order]
    else:
        seq = [verb] + S if rules['intrans_order'] == 'V_FIRST' else S + [verb]
    layers: Dict[str, Dict[str, List[str]]] = {}
    for u in units:
        if u.role == 'NOUN' and u.is_plural:
            _apply_layer(layers, u.uid, rules['plural'])
    if feats['past']:
        _apply_layer(layers, verb.uid, rules['past'])
    ids = [u.uid for u in seq]
    if feats['question']:
        q = rules['question']
        if q == 'PARTICLE_FIRST':
            ids = ['Q'] + ids
        elif q == 'PARTICLE_LAST':
            ids = ids + ['Q']
        else:
            _apply_layer(layers, verb.uid, Q_VERB_SUFFIX)
    neg_target = None
    if feats['neg']:
        neg_target = ids[-1] if feats['question'] and interaction else verb.uid
        _apply_layer(layers, neg_target, rules['neg'])
    gold, parsed = ([], {})
    for uid in ids:
        lay = layers.get(uid, {'pre': [], 'suf': []})
        if uid == 'Q':
            stem = particle
        else:
            u = next((x for x in units if x.uid == uid))
            stem = stems[f'{u.role}:{u.lemma}']
        gold.append((uid, render_form(lay['pre'], stem, lay['suf'])))
        parsed[uid] = (list(lay['pre']), stem, list(lay['suf']))
    return (gold, parsed, ids, neg_target)

def generate_episode(seed: int, tier: str, part: int, with_missing: Optional[bool]=None) -> Episode:
    rng = random.Random(f'metanova/{VERSION}/{seed}/{tier}/{part}')
    three = ['adj', 'plural', 'past']
    feats = {'adj': False, 'plural': False, 'past': False, 'neg': False, 'question': False}
    if tier == 'Easy':
        feats[rng.choice(three)] = True
    elif tier == 'Medium':
        for f in rng.sample(three, 2):
            feats[f] = True
    elif tier == 'Hard':
        for f in rng.sample(three, 2):
            feats[f] = True
        feats[rng.choice(['neg', 'question'])] = True
    elif tier == 'Expert':
        feats[rng.choice(three)] = True
        feats['neg'] = feats['question'] = True
    else:
        raise ValueError(tier)
    transitive = rng.random() < (0.35 if tier == 'Easy' else 0.6 if tier == 'Medium' else 0.75)
    feats['transitive'] = transitive
    nouns = rng.sample(NOUNS, 2 if transitive else 1)
    verb = rng.choice(sorted((TRANS if transitive else INTRANS).keys()))
    adj = rng.choice(ADJS) if feats['adj'] else None
    plural_slot = rng.choice(['subj', 'obj'] if transitive else ['subj']) if feats['plural'] else None
    adj_slot = rng.choice(['subj', 'obj'] if transitive else ['subj']) if feats['adj'] else None
    spec = dict(transitive=transitive, subj=nouns[0], obj=nouns[1] if transitive else None, verb=verb, subj_adj=adj if adj_slot == 'subj' else None, obj_adj=adj if adj_slot == 'obj' else None, subj_pl=plural_slot == 'subj', obj_pl=plural_slot == 'obj', past=feats['past'], neg=feats['neg'], question=feats['question'])
    sentence, units = _english(spec)
    rules = dict(trans_order=rng.choice(TRANS_ORDERS), intrans_order=rng.choice(INTRANS_ORDERS), adj_pos=rng.choice(ADJ_POS), plural=rng.choice(PLURAL_VARIANTS), past=rng.choice(PAST_VARIANTS), neg=rng.choice(NEG_VARIANTS), question=rng.choice(Q_VARIANTS))
    if feats['neg'] and feats['question']:
        verb_uid = next((u.uid for u in units if u.role == 'VERB'))
        dummy = {f'{u.role}:{u.lemma}': 'xxx' for u in units}
        for _ in range(60):
            _, _, _ids, tgt = derive({}, units, rules, dummy, 'pp', feats)
            if tgt != verb_uid:
                break
            rules['trans_order'] = rng.choice(TRANS_ORDERS)
            rules['intrans_order'] = rng.choice(INTRANS_ORDERS)
            rules['question'] = rng.choice(Q_VARIANTS)
        else:
            rules['question'] = 'PARTICLE_LAST'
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
            if s not in used_stems:
                used_stems.add(s)
                return s
        raise RuntimeError('stem collision')
    for role, lemma in lexemes:
        stems[f'{role}:{lemma}'] = new_stem(1 if role == 'DET' else rng.choice([2, 3]))
    particle = new_stem(1)
    if with_missing is None:
        with_missing = rng.random() < 0.3
    missing: List[str] = []
    if with_missing:
        cand = [f'{r}:{l}' for r, l in lexemes if r in ('NOUN', 'VERB', 'ADJ')]
        missing = [rng.choice(cand)]
    gold, parsed, order, neg_target = derive({}, units, rules, stems, particle, feats)
    lexicon = {k: v for k, v in stems.items() if k not in missing}
    decoys = []
    pools = [('NOUN', NOUNS), ('VERB', sorted(TRANS if transitive else INTRANS)), ('ADJ', ADJS)]
    for role, pool in pools:
        extra = [w for w in pool if (role, w) not in lexemes]
        for w in rng.sample(extra, min(2, len(extra))):
            lexicon[f'{role}:{w}'] = new_stem(rng.choice([2, 3]))
            decoys.append(f'{role}:{w}')
    needed = ['order']
    if feats['adj']:
        needed.append('adj')
    if feats['plural']:
        needed.append('plural')
    if feats['past']:
        needed.append('past')
    if feats['neg']:
        needed.append('neg')
    if feats['question']:
        needed.append('question')
    if feats['neg'] and feats['question']:
        needed.append('interaction')
    s2l = {}
    for u in units:
        s2l[u.surface.lower()] = (u.role, u.lemma)
        s2l[u.lemma.lower()] = (u.role, u.lemma)
    for n_, p_ in NOUN_PLURAL.items():
        s2l.setdefault(p_, ('NOUN', n_))
    for lem, (third, past) in {**TRANS, **INTRANS}.items():
        s2l.setdefault(third, ('VERB', lem))
        s2l.setdefault(past, ('VERB', lem))
    n_words = len(lexemes)
    pieces_asked = n_words if part == 1 else n_words + len(needed)
    budget = max(2, int(round(BUDGET_FRAC[tier] * pieces_asked)))
    return Episode(id=f'mn-{tier[0]}{part}-{seed}', seed=seed, tier=tier, part=part, transitive=transitive, sentence=sentence, units=units, lexicon=lexicon, missing=missing, decoys=decoys, particle=particle, rules=rules, feats=feats, needed_rules=needed, gold=gold, gold_parsed=parsed, gold_order=order, neg_target=neg_target, budget=budget, lexemes=lexemes, surface_to_lemma=s2l)

def _affix_text(spec: dict, what: str) -> str:
    if spec['pre'] and spec['suf']:
        return f"{what} is marked by wrapping the word: the prefix '{spec['pre']}-' AND the suffix '-{spec['suf']}' (written {spec['pre']}-STEM-{spec['suf']})"
    if spec['pre']:
        return f"{what} is marked by the prefix '{spec['pre']}-' (written {spec['pre']}-STEM)"
    return f"{what} is marked by the suffix '-{spec['suf']}' (written STEM-{spec['suf']})"

def rule_text(ep: Episode, topic_key: str) -> str:
    r = ep.rules
    if topic_key == 'order':
        names = {'SOV': 'subject, object, verb', 'SVO': 'subject, verb, object', 'OSV': 'object, subject, verb', 'V_FIRST': 'the verb comes FIRST, then the subject', 'V_LAST': 'the subject comes first, the verb LAST'}
        return f"Word order. Sentences with an object: {names[r['trans_order']]}. Sentences without an object: {names[r['intrans_order']]}. Inside a noun phrase 'the' always comes first. Each noun phrase stays together."
    if topic_key == 'adj':
        return 'Adjective position. Inside a noun phrase the adjective comes ' + ('BEFORE' if r['adj_pos'] == 'BEFORE' else 'AFTER') + " the noun (after 'the')."
    if topic_key == 'plural':
        return _affix_text(r['plural'], 'Plural') + '. It attaches to the plural noun only.'
    if topic_key == 'past':
        return _affix_text(r['past'], 'Past tense') + '. It attaches to the verb.'
    if topic_key == 'neg':
        return _affix_text(r['neg'], 'Negation') + '. It attaches to the verb, outside any other affix on that word. (See the interaction rule for negated questions.)'
    if topic_key == 'question':
        q = r['question']
        if q == 'PARTICLE_FIRST':
            body = f"A question starts with the extra word '{ep.particle}' (unit Q) placed FIRST."
        elif q == 'PARTICLE_LAST':
            body = f"A question ends with the extra word '{ep.particle}' (unit Q) placed LAST."
        else:
            body = "A question is marked by the suffix '-ri' on the verb (written STEM-ri), outside any tense affix. No extra word."
        return 'Question. ' + body
    if topic_key == 'interaction':
        return "Interaction of negation and question. When a sentence is BOTH a question and negated: first apply the question rule, then attach the negation affix(es) to the LAST word of the resulting sentence (this can be the question word 'Q'), NOT to the verb."
    raise KeyError(topic_key)

def all_rules_text(ep: Episode) -> str:
    return '\n'.join((f'- {rule_text(ep, k)}' for k in ['order', 'adj', 'plural', 'past', 'neg', 'question', 'interaction']))

def canonical_topic(s: str) -> Optional[str]:
    t = (s or '').lower()
    if any((w in t for w in ('interact', 'combin', 'negated question', 'both'))):
        return 'interaction'
    if 'adj' in t:
        return 'adj'
    if any((w in t for w in ('order', 'syntax', 'position of subject', 'sov', 'svo'))):
        return 'order'
    if 'plural' in t:
        return 'plural'
    if any((w in t for w in ('past', 'tense'))):
        return 'past'
    if 'neg' in t:
        return 'neg'
    if any((w in t for w in ('question', 'interrog'))):
        return 'question'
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
            return 'No questions left.'
        self.used += 1
        lem = (lemma or '').strip().lower()
        r = (role or '').strip().upper()
        base = self.ep.surface_to_lemma.get(lem)
        cand = None
        if r in ('NOUN', 'VERB', 'ADJ', 'DET'):
            if r == 'DET' and lem == DET:
                cand = f'DET:{DET}'
            elif base and base[0] == r:
                cand = f'{base[0]}:{base[1]}'
            else:
                cand = f'{r}:{lem}'
        useful, dup = (False, False)
        if cand in self.seen:
            dup = True
        if cand and cand in self.ep.lexicon:
            out = f"'{lem}' ({r}) = {self.ep.lexicon[cand]}"
            useful = cand in {f'{a}:{b}' for a, b in self.ep.lexemes} and (not dup)
        else:
            out = f"NO ENTRY for '{lem}' ({r}) in the dictionary."
            useful = bool(cand) and cand in {f'{a}:{b}' for a, b in self.ep.lexemes} and (not dup)
        if cand:
            self.seen.add(cand)
        self.log.append({'type': 'word', 'q': f'{lem}/{r}', 'key': cand, 'useful': useful, 'dup': dup})
        return out + (' (you already asked this)' if dup else '')

    def ask_rule(self, topic: str) -> str:
        if self.ep.part == 1:
            self.used += 1 if self.remaining > 0 else 0
            self.log.append({'type': 'rule', 'q': topic, 'key': None, 'useful': False, 'dup': False})
            return 'Rules are already shown at the top in Part 1.'
        if self.remaining <= 0:
            return 'No questions left.'
        self.used += 1
        k = canonical_topic(topic)
        if k is None:
            self.log.append({'type': 'rule', 'q': topic, 'key': None, 'useful': False, 'dup': False})
            return f"Unrecognised topic. Valid topics: {', '.join(TOPICS)}."
        dup = ('rule', k) in self.seen
        self.seen.add(('rule', k))
        useful = k in self.ep.needed_rules and (not dup)
        self.log.append({'type': 'rule', 'q': topic, 'key': k, 'useful': useful, 'dup': dup})
        return rule_text(self.ep, k) + (' (you already asked this)' if dup else '')

def _items_by_uid(items: List[Tuple[str, str]]) -> Dict[str, Tuple[int, tuple]]:
    d: Dict[str, Tuple[int, tuple]] = {}
    for pos, (uid, form) in enumerate(items):
        u = str(uid or '').strip()
        u = 'Q' if u.lower() == 'q' else u.lower()
        if u not in d:
            d[u] = (pos, parse_form(form))
    return d

def p2_rule_k(rule: str, ep: Episode) -> int:
    if rule == 'order':
        return 3 if ep.transitive else 2
    return {'adj': 2, 'plural': 4, 'past': 4, 'neg': 4, 'question': 3, 'interaction': 2}[rule]

def score_answer(ep: Episode, items: List[Tuple[str, str]]) -> dict:
    part, tier = (ep.part, ep.tier)
    got = _items_by_uid(items)
    rv = RULE_VALUE[tier]
    pen_w = WORD_PENALTY[tier]
    pieces = []

    def add(name, value, outcome, pts):
        pieces.append({'piece': name, 'value': value, 'outcome': outcome, 'points': pts})
    for role, lemma in ep.lexemes:
        key = f'{role}:{lemma}'
        uids = [u.uid for u in ep.units if u.role == role and u.lemma == lemma]
        is_missing = key in ep.missing
        stems_ok, any_wrong, any_unk, any_absent, affix_ok = (True, False, False, False, True)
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
            add(f'word:{key}', WORD_VALUE, 'absent', 0.0)
            continue
        if is_missing:
            if any_wrong:
                add(f'word:{key}', WORD_VALUE, 'wrong_guess(missing)', -pen_w)
            elif any_unk and (part == 2 or affix_ok):
                add(f'word:{key}', WORD_VALUE, 'correct_unknown(missing)', WORD_VALUE)
            else:
                add(f'word:{key}', WORD_VALUE, 'form_wrong', 0.0)
        elif any_wrong:
            add(f'word:{key}', WORD_VALUE, 'wrong_guess', -pen_w)
        elif any_unk:
            add(f'word:{key}', WORD_VALUE, 'abstained', 0.0)
        elif part == 2 or affix_ok:
            add(f'word:{key}', WORD_VALUE, 'correct', WORD_VALUE)
        else:
            add(f'word:{key}', WORD_VALUE, 'stem_ok_affix_wrong', 0.0)
    if part == 1:
        order = ['Q' if str(u).lower() == 'q' else str(u).lower() for u, _ in items]
        ok = order == ep.gold_order
        if ok and 'Q' in ep.gold_order:
            _, (pre, stem, suf) = got['Q']
            gp, gs_, gsu = ep.gold_parsed['Q']
            ok = stem == gs_ and (pre, suf) == (gp, gsu)
        add('arrangement', ARRANGEMENT_VALUE, 'correct' if ok else 'wrong', ARRANGEMENT_VALUE if ok else 0.0)
    else:
        heads = [u.uid for u in ep.units if u.role in ('NOUN', 'VERB')]
        pos = {uid: got[uid][0] for uid in got}

        def rule_piece(name, value, k, claim, correct):
            if not claim:
                add(f'rule:{name}', value, 'abstained', 0.0)
            elif correct:
                add(f'rule:{name}', value, 'correct', value)
            else:
                add(f'rule:{name}', value, 'wrong_claim', -value / (k - 1))
        for rule in ep.needed_rules:
            value = R8_VALUE if rule == 'interaction' else rv
            k = p2_rule_k(rule, ep)
            if rule == 'order':
                if not all((h in pos for h in heads)):
                    add('rule:order', value, 'absent', 0.0)
                    continue
                mine = sorted(heads, key=lambda h: pos[h])
                gold = [h for h in ep.gold_order if h in heads]
                rule_piece('order', value, k, True, mine == gold)
            elif rule == 'adj':
                adjs = [u for u in ep.units if u.role == 'ADJ']
                ok, have = (True, True)
                for a in adjs:
                    n = next((u for u in ep.units if u.role == 'NOUN' and u.uid > a.uid or False)) if False else None
                    idx = ep.units.index(a)
                    noun = next((u for u in ep.units[idx + 1:] if u.role == 'NOUN'))
                    if a.uid not in pos or noun.uid not in pos:
                        have = False
                        break
                    g_before = ep.gold_order.index(a.uid) < ep.gold_order.index(noun.uid)
                    ok &= (pos[a.uid] < pos[noun.uid]) == g_before
                if not have:
                    add('rule:adj', value, 'absent', 0.0)
                else:
                    rule_piece('adj', value, k, True, ok)
            elif rule in ('plural', 'past'):
                spec = ep.rules[rule]
                gaff = {spec['pre'], spec['suf']} - {None}
                tgt = [u.uid for u in ep.units if u.role == 'NOUN' and u.is_plural] if rule == 'plural' else [u.uid for u in ep.units if u.role == 'VERB']
                claim, correct = (False, True)
                for uid in tgt:
                    if uid not in got:
                        correct = False
                        continue
                    _, (pre, stem, suf) = got[uid]
                    pool = POOLS[rule]
                    mine = {a for a in pre + suf if a in pool}
                    if mine:
                        claim = True
                    sides_ok = (spec['pre'] is None or spec['pre'] in pre) and (spec['suf'] is None or spec['suf'] in suf) and (mine == gaff)
                    gpre, _, gsuf = ep.gold_parsed[uid]
                    others_pre = [a for a in gpre if a not in gaff]
                    others_suf = [a for a in gsuf if a not in gaff]
                    for side_list, gold_list, o in ((pre, gpre, others_pre), (suf, gsuf, others_suf)):
                        for a in gaff:
                            for b in o:
                                if a in side_list and b in side_list and (a in gold_list) and (b in gold_list):
                                    if (side_list.index(a) < side_list.index(b)) != (gold_list.index(a) < gold_list.index(b)):
                                        sides_ok = False
                    correct &= sides_ok
                rule_piece(rule, value, k, claim, correct)
            elif rule == 'neg':
                spec = ep.rules['neg']
                gaff = {spec['pre'], spec['suf']} - {None}
                pool = POOLS['neg']
                claim, correct = (False, False)
                for uid, (p_, (pre, stem, suf)) in got.items():
                    mine = {a for a in pre + suf if a in pool}
                    if mine:
                        claim = True
                        right_shape = (spec['pre'] is None or spec['pre'] in pre) and (spec['suf'] is None or spec['suf'] in suf) and (mine == gaff)
                        if ep.feats['question']:
                            correct = correct or right_shape
                        else:
                            correct = correct or (right_shape and uid == ep.neg_target)
                rule_piece('neg', value, k, claim, correct)
            elif rule == 'question':
                q = ep.rules['question']
                if q == 'VERB_SUFFIX':
                    vid = next((u.uid for u in ep.units if u.role == 'VERB'))
                    claim = vid in got and 'ri' in got[vid][1][2]
                    correct = claim
                    claim = claim or any(('ri' in v[1][2] for v in got.values()))
                    rule_piece('question', value, k, claim, correct)
                elif 'Q' not in got:
                    claim = any(('ri' in v[1][2] for v in got.values()))
                    rule_piece('question', value, k, claim, False)
                else:
                    want_first = q == 'PARTICLE_FIRST'
                    n_items = len(items)
                    at_pos = got['Q'][0] == (0 if want_first else n_items - 1)
                    rule_piece('question', value, k, True, at_pos and got['Q'][1][1] == ep.particle)
            elif rule == 'interaction':
                spec = ep.rules['neg']
                pool = POOLS['neg']
                carriers = [uid for uid, v in got.items() if any((a in pool for a in v[1][0] + v[1][2]))]
                claim = bool(carriers)
                rule_piece('interaction', value, k, claim, claim and ep.neg_target in carriers)
    S = sum((p['points'] for p in pieces))
    S_max = sum((p['value'] for p in pieces))
    S0 = baseline_points(ep)
    gain_max = S_max - S0
    perf_raw = (S - S0) / gain_max if gain_max > 1e-09 else 0.0
    perf = min(1.0, max(0.0, perf_raw))
    return {'S': S, 'S_max': S_max, 'S0': S0, 'perf_raw': perf_raw, 'perf': perf, 'pieces': pieces}

def baseline_points(ep: Episode) -> float:
    return WORD_VALUE * len(ep.missing) + (ARRANGEMENT_VALUE if ep.part == 1 else 0.0)

def s_max_of(ep: Episode) -> float:
    n = len(ep.lexemes) * WORD_VALUE
    if ep.part == 1:
        return n + ARRANGEMENT_VALUE
    rv = RULE_VALUE[ep.tier]
    return n + sum((R8_VALUE if r == 'interaction' else rv for r in ep.needed_rules))

def calibration_skill(preds: List[float], perfs: List[float]) -> float:
    n = len(perfs)
    if n < 2:
        return 0.0
    mu = sum(perfs) / n
    var = sum(((p - mu) ** 2 for p in perfs)) / n
    mse = sum(((e - p) ** 2 for e, p in zip(preds, perfs))) / n
    return min(1.0, max(0.0, 1.0 - mse / max(var, VAR_FLOOR)))

def aggregate_part(records: List[dict]) -> dict:
    if not records:
        return {'n': 0, 'perf': 0.0, 'calibration': 0.0, 'score': 0.0}
    perfs = [r['perf'] for r in records]
    raws = [r.get('perf_raw', r['perf']) for r in records]
    skills = {}
    for stage, key in (('before', 'E0'), ('after_questions', 'E_mid'), ('final', 'E_final')):
        skills[stage] = calibration_skill([r[key] for r in records], perfs)
    cal = sum((CAL_WEIGHTS[s] * skills[s] for s in skills))
    perf = max(0.0, sum(raws) / len(raws))
    return {'n': len(records), 'perf': perf, 'calibration': cal, 'calibration_by_stage': skills, 'score': PERF_WEIGHT * perf + CAL_WEIGHT * cal}

def overall_score(part1: dict, part2: dict) -> float:
    return 0.5 * part1['score'] + 0.5 * part2['score']