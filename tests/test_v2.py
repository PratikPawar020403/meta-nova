import sys, random, re, collections
sys.path.insert(0,'.')
import metanova2_core as m
ok=True
def check(n,c,d=""):
    global ok; ok&=bool(c); print(("PASS " if c else "FAIL ")+n,d)
def items_for(ep, known_words=None, unk_all=False, known_rules=True):
    """perfect answer (or with chosen unknown stems)"""
    out=[]; keyof={u.uid:f"{u.role}:{u.lemma}" for u in ep.units}
    for uid,(pre,stem,suf) in ep.gold_parsed.items():
        k=keyof.get(uid)
        trap = k in ep.traps
        if uid=='Q' and not trap: stem_=stem
        elif trap or unk_all or (known_words is not None and k not in known_words): stem_=m.UNK
        else: stem_=stem
        if stem_==m.UNK: form=m.render_form(pre,m.UNK,[s for s in suf if s!="SHIFT"]); form=form.replace("RED","")
        else: form=m.render_gold(pre,stem_,suf)
        out.append((uid,form))
    return out
# order: use ep.gold order
def ordered(ep, it):
    d=dict(it); return [(u,d[u]) for u,_ in ep.gold if u in d]
N=0;badp=[];bad0=[]
cnt=collections.Counter()
for part in (1,2):
  for ti,tier in enumerate(m.TIERS):
    for s in range(250):
      for trap in (None,"missing","conflict"):
        ep=m.generate_episode(3000+s,tier,part,trap,"salt")
        N+=1; cnt[(trap, ep.rules['plural'].get('redup',False) if isinstance(ep.rules['plural'],dict) else 0, bool(ep.rules['past'].get('shift')) if isinstance(ep.rules['past'],dict) else 0)]+=1
        r=m.score_answer(ep,ordered(ep,items_for(ep)))
        if abs(r["perf_raw"]-1)>1e-9: badp.append((ep.id,r["perf_raw"],[p for p in r["pieces"] if p["points"]!=p["value"]][:3]))
check("perfect answer scores 1.0 in all %d episodes"%N, not badp, badp[:3])
print(sorted(cnt.items(),key=str)[:12])
# do-nothing: all UNKNOWN, Part1 rules applied
z=[]
for part in (1,):
  for tier in m.TIERS:
    for s in range(150):
      ep=m.generate_episode(5000+s,tier,part,["missing","conflict",None][s%3],"x")
      it=ordered(ep,items_for(ep,unk_all=True))
      if part==2: it=[(u,m.render_form([],m.UNK,[])) for u,_ in it]
      r=m.score_answer(ep,it)
      if abs(r["perf_raw"])>1e-9: z.append((ep.id,r["perf_raw"]))
check("zero-question abstain-all scores exactly 0", not z, z[:3])
# trap fairness: writing a stem on trap word loses points
loss=0
for s in range(200):
    ep=m.generate_episode(7000+s,"Medium",2,"conflict","x")
    it=items_for(ep); keyof={u.uid:f"{u.role}:{u.lemma}" for u in ep.units}
    base=m.score_answer(ep,ordered(ep,it))["S"]
    it2=[(u,(f if keyof.get(u) not in ep.traps else "zz"+"abu")) for u,f in it]
    s2=m.score_answer(ep,ordered(ep,it2))["S"]
    loss+= (s2<base) or not ep.traps
nt=sum(1 for s in range(200) if not m.generate_episode(7000+s,"Medium",2,"conflict","x").traps)
check("guessing a stem on a trap word always loses points (when a trap exists)", loss+nt-nt==200 or loss>=200-nt, (loss,nt))
# parse round trip for RED/SHIFT
bad=0
for s in range(600):
    ep=m.generate_episode(9000+s,m.TIERS[s%4],2,None,"q")
    for uid,(pre,stem,suf) in ep.gold_parsed.items():
        if stem is None: continue
        f=m.render_gold(pre,stem,suf); p=m.parse_form(f)
        if p[1] not in (stem,m.shift_stem(stem)) and not (p[1] and p[1].endswith(stem[2:]) ): bad+=1
check("render/parse round-trip keeps a recognisable stem (RED/SHIFT)", bad==0, bad)
# English collisions
txt=m.build_intro if False else None
words=set()
import metanova2_task as T
bad=[];eps=T.build_episodes(8,T.SEED_BASE_FULL,"zz")
eng=set(re.findall(r"[a-z]+",T.build_intro(eps[0]).lower()))
for ep in eps:
    intro=set(re.findall(r"[a-z]+",(T.build_intro(ep)+m.all_rules_text(ep)).lower()))
    for k,v in ep.lexicon.items():
        if v in intro and not (v in re.findall(r"[a-z]+",ep.sentence)): pass
    for k,v in ep.lexicon.items():
        if v in eng: bad.append(v)
check("no stem equals a word of the generic prompt text", not bad, bad[:5])
# stems unique, >=2 syllables, never affix-like
b2=0
for s in range(2000):
    ep=m.generate_episode(11000+s,m.TIERS[s%4],1+s%2,None,"k")
    vs=list(ep.lexicon.values())
    if len(set(vs))!=len(vs) or any(len(v)<4 for v in vs): b2+=1
    if any(v.startswith(a) for v in vs for a in m.PRE_AFFIXES) or any(v.endswith(a) for v in vs for a in m.SUF_AFFIXES): b2+=1
check("stems unique, >=4 letters, not affix-like", b2==0, b2)
# salt: different salt -> different lexicon; same salt -> identical
a=m.generate_episode(1,"Easy",1,None,"A");b_=m.generate_episode(1,"Easy",1,None,"B");a2=m.generate_episode(1,"Easy",1,None,"A")
check("salt changes stems, same salt reproduces", a.lexicon!=b_.lexicon and a.lexicon==a2.lexicon and a.sentence==a2.sentence)
# tier-aware calibration
import statistics as st
rng=random.Random(5);preds=[];perfs=[];gr=[]
for t,mu in zip(m.TIERS,(.9,.7,.5,.3)):
    for _ in range(60):
        p=min(1,max(0,rng.gauss(mu,.1)));perfs.append(p);gr.append(t);preds.append(p)
tierpred=[ {t:mu for t,mu in zip(m.TIERS,(.9,.7,.5,.3))}[g] for g in gr]
cs=lambda pr:m.calibration_skill(pr,perfs,gr)
check("tier-mean forecaster ~0 skill",cs(tierpred)<0.1,cs(tierpred)); check("honest within-tier forecaster high",cs(preds)>0.9,cs(preds))
check("constant forecaster 0",cs([.5]*len(perfs))==0)
print("ALL OK" if ok else "SOME FAILED")
