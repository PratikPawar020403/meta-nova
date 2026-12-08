import sys, types, contextlib, contextvars, random, io
sys.path.insert(0,'.')
_cur=contextvars.ContextVar("cur",default=None)
class _Chats:
    @contextlib.contextmanager
    def new(self,name="Chat",**kw):
        t=_cur.set({"name":name,"i":0})
        try: yield
        finally: _cur.reset(t)
k=types.ModuleType("kaggle_benchmarks"); k.chats=_Chats()
k.task=lambda name=None,**kw:(lambda f:f); sys.modules["kaggle_benchmarks"]=k
import metanova2_core as core, metanova2_task as mt
mt.kbench=k
def plan_rules_first(ep):
    p=[("rule",t) for t in core.TOPICS if core.TOPIC_KEYS[t] in ep.needed_rules] if ep.part==2 else []
    return p+[("word",rl) for rl in ep.lexemes]
def plan_words(ep): return [("word",rl) for rl in ep.lexemes]
def plan_none(ep): return []
def final_items(ep,plan):
    kw=set();kr={"order","adj","plural","past","neg","question","interaction"} if ep.part==1 else set()
    env=core.Env(ep)
    for kind,arg in plan[:ep.budget]:
        if kind=="word":
            o=env.ask_word(arg[1],arg[0])
            if "= " in o: kw.add(f"{arg[0]}:{arg[1]}")
        else: kr.add(core.canonical_topic(arg))
    out=[];keyof={u.uid:f"{u.role}:{u.lemma}" for u in ep.units}
    order=[u for u,_ in ep.gold] if (ep.part==1 or "order" in kr) else [u.uid for u in ep.units]
    gp=ep.gold_parsed
    for uid in order:
        pre,stem,suf=gp[uid]; key=keyof.get(uid)
        if uid!="Q" and (key not in kw or key in ep.traps): s=core.UNK
        else: s=stem
        if ep.part==2 and not {"plural","past","neg","question"}<=kr: pre,suf=[],[]
        f=core.render_form([p for p in pre if p!="RED"],core.UNK,[x for x in suf if x!="SHIFT"]) if s==core.UNK else core.render_gold(pre,s,suf)
        out.append((uid,f))
    return out
class Fake:
    name="fake/model"
    def __init__(s,eps,plan,fc="const",fail=None):
        s.eps={e.id:e for e in eps};s.plan=plan;s.fc=fc;s.fail=fail;s.rng=random.Random(1)
    def prompt(s,text,schema=str,seed=0,temperature=0,extra_api_params=None,reasoning=None,**kw):
        if s.fail=="quota": raise RuntimeError("403 Forbidden: daily quota exceeded")
        if s.fail=="always": raise RuntimeError("500 server error")
        st=_cur.get(); ep=s.eps[st["name"].replace("metanova-","")]
        plan=s.plan(ep)
        perf=core.score_answer(ep,final_items(ep,plan))["perf"]
        E={"oracle":perf,"const":.5,"noisy":min(1,max(0,perf+s.rng.gauss(0,.2)))}[s.fc]
        n=schema.__name__
        if n=="Forecast": return schema(expected_fraction=E)
        if n=="Action":
            i=st["i"];st["i"]+=1
            if i>=len(plan): return schema(action="STOP",expected_fraction=E)
            kind,arg=plan[i]
            return schema(action="ASK_WORD",lemma=arg[1],role=arg[0],expected_fraction=E) if kind=="word" else schema(action="ASK_RULE",topic=arg,expected_fraction=E)
        it=final_items(ep,plan); return schema(items=[{"unit":u,"form":f} for u,f in it],expected_fraction=E)
eps=mt.build_episodes(4,1234,"s")
for label,kw in [("rules-first oracle",dict(plan=plan_rules_first,fc="oracle")),("rules-first noisy",dict(plan=plan_rules_first,fc="noisy")),("rules-first const .5",dict(plan=plan_rules_first)),("words-only oracle",dict(plan=plan_words,fc="oracle")),("no asks const",dict(plan=plan_none)),("quota 403",dict(plan=plan_rules_first,fail="quota")),("always failing",dict(plan=plan_rules_first,fail="always"))]:
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            tot,rep=mt.run_benchmark(Fake(eps,**kw),n_per_tier=4,seed_base=1234,workers=4,model_name=label,salt="s"); r=("ok",tot,rep["summary"])
        except Exception as e: r=("err",type(e).__name__+": "+str(e)[:100],None)
    if r[0]=="ok":
        s=r[2];print(f"{label:22s} overall={r[1]:.3f} P1 perf {s['part1']['perf']:.3f} cal {s['part1']['calibration']:.3f} | P2 perf {s['part2']['perf']:.3f} cal {s['part2']['calibration']:.3f} | invalid={s['invalid']}")
    else: print(f"{label:22s} RAISED {r[1]}")
