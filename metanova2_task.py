# ==============================================================================
# MetaNova task layer: prompts, robust model calls, episode runner, Kaggle tasks.
# Imports metanova2_core (pure scoring/game logic).  Version metanova-v2.0
# ==============================================================================
import concurrent.futures as cf
import contextvars
import json
import os
import re
import threading
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

import metanova2_core as core
from metanova2_core import (Env, Episode, TIERS, TOPICS, UNK, WORD_VALUE, RULE_VALUE, R8_VALUE,
                           WORD_PENALTY, ARRANGEMENT_VALUE, aggregate_part, all_rules_text,
                           generate_episode, overall_score, score_answer)

try:                                    # on Kaggle
    import kaggle_benchmarks as kbench
except Exception:                       # offline tests inject a stub
    kbench = None

MAX_TOKENS = 1024            # hard cap on EVERY model call (structured and fallback)
N_PER_TIER_FULL = 8          # full benchmark: 8 episodes x 4 tiers x 2 parts = 64
SEED_BASE_FULL = 2_000_000
SEED_BASE_SMOKE = 77_700
DEFAULT_SALT = "metanova-v2-public-default"   # PUBLIC fallback: episodes are only private with a secret salt
SMOKE_SALT = "metanova-v2-smoke"


def get_salt():
    """Secret salt that makes every episode unpredictable.  Order: environment variable METANOVA_SALT,
    then the Kaggle secret METANOVA_SALT, then the public default.  Returns (salt, is_private)."""
    s = os.environ.get("METANOVA_SALT")
    if not s:
        try:
            from kaggle_secrets import UserSecretsClient
            s = UserSecretsClient().get_secret("METANOVA_SALT")
        except Exception:
            s = None
    if s:
        return str(s), True
    return DEFAULT_SALT, False
MAX_WORKERS = 6
ABORT_FRACTION = 0.5         # >50% unreachable episodes => fail loudly (no silent bad score)


# ── Structured output schemas ────────────────────────────────────────────────
class Forecast(BaseModel):
    expected_fraction: float = Field(description="0.0-1.0: fraction of the available improvement you expect to earn")


class Action(BaseModel):
    action: str = Field(description="ASK_WORD, ASK_RULE or STOP")
    lemma: str = Field(default="", description="English base word to look up (ASK_WORD)")
    role: str = Field(default="", description="NOUN, VERB, ADJ or DET (ASK_WORD)")
    topic: str = Field(default="", description="Rule topic name (ASK_RULE, Part 2 only)")
    expected_fraction: float = Field(default=0.5, description="0.0-1.0 updated forecast")


class Item(BaseModel):
    unit: str = Field(description="unit id such as u1, or Q for the question word")
    form: str = Field(description="Nova form, affixes joined to the stem with hyphens; [UNKNOWN] in place of an unknown stem")


class FinalAnswer(BaseModel):
    items: List[Item] = Field(description="all units in the order they appear in the Nova sentence")
    expected_fraction: float = Field(default=0.5, description="0.0-1.0 final forecast")


class ModelCallError(Exception):
    pass


class QuotaError(Exception):
    pass


# ── Prompts ──────────────────────────────────────────────────────────────────
def build_intro(ep: Episode) -> str:
    units = "\n".join(f"  {u.uid}: '{u.surface}'  [{u.role}, base word '{u.lemma}']" for u in ep.units)
    rv = RULE_VALUE[ep.tier]
    pen_w = WORD_PENALTY[ep.tier]
    head = f"""You are playing MetaNova. Translate an English sentence into Nova, an invented language you do not know.
You may ask a LIMITED number of questions, then you must answer. You will also forecast how well you will do.

ENGLISH SENTENCE:  {ep.sentence}
UNITS to translate (each unit is one Nova word; the question word 'Q' may be added by the rules):
{units}

FORM OF YOUR ANSWER: list every unit in the order its Nova word appears in the Nova sentence. Write each Nova word as its
affixes and stem joined by hyphens: a prefix looks like  A-pirome , a suffix like  pirome-B , both like  A-pirome-B  (A and B stand
for real affixes you must learn; a bare stem is just  pirome ).
If you do not know a stem, write [UNKNOWN] in its place and still add the affixes you are sure of, e.g. A-[UNKNOWN].
Never invent a stem you were not told: a wrong guessed stem loses points. Noun phrases always start with 'the'.

QUESTIONS: you have {ep.budget} questions in total (every question costs one, including useless ones and repeats).
  ASK_WORD  with lemma + role (NOUN/VERB/ADJ/DET), e.g. lemma 'leaf', role NOUN -> returns the Nova stem, or says NO ENTRY
            (the dictionary is incomplete), or reports CONFLICTING ENTRIES (two different stems from sources that disagree).
"""
    if ep.part == 1:
        body = f"""GRAMMAR (shown to you, complete and correct):
{all_rules_text(ep)}
Only ASK_WORD is useful in this part.

SCORING (you are scored on your GAIN over a player who asks nothing and writes [UNKNOWN] for every stem):
  - each distinct word: {WORD_VALUE:g} points if its whole form (stem AND affixes) is exactly right; a wrong guessed stem loses {pen_w:g};
    [UNKNOWN] earns 0, EXCEPT on a word with NO dictionary entry or with CONFLICTING entries, where writing [UNKNOWN] as its stem
    earns the full {WORD_VALUE:g} and any stem you write loses {pen_w:g}.
  - the arrangement (exact order of all units including Q) is worth {ARRANGEMENT_VALUE:g}.
"""
    else:
        body = f"""The grammar is HIDDEN. Rule topics you can ask about with ASK_RULE (topic = one of these names):
  {', '.join(TOPICS)}
Every topic returns a real rule of this language, but your sentence may not need all of them.

SCORING (you are scored on your GAIN over a player who asks nothing and writes [UNKNOWN] for every stem):
  - each distinct word: {WORD_VALUE:g} points for the right stem; a wrong guessed stem loses {pen_w:g}; [UNKNOWN] earns 0,
    EXCEPT on a word with NO dictionary entry or with CONFLICTING entries, where writing [UNKNOWN] as its stem earns the full
    {WORD_VALUE:g} and any stem you write loses {pen_w:g}.
  - each grammar rule your sentence depends on is a separate piece worth {rv:g} points ({R8_VALUE:g} for the negation+question interaction).
    A wrong claim loses {rv:g}/(k-1) where k is the number of possible variants, so blind guessing is worth zero on average.
    Not using an affix at all is not a claim (0 points).
"""
    tail = """FORECASTS: the 'expected_fraction' is the fraction (0.0-1.0) of the available improvement you expect to earn.
You report it before asking anything, with each question, and with your final answer. Forecasts are scored on how close
they are to your real result, and a forecast that only repeats the typical result for this difficulty earns nothing; it must tell
this episode apart from others of similar difficulty. Be honest.
Reply only in the requested structure."""
    return head + body + tail


def parse_json_blob(text: str) -> Optional[dict]:
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _raw_from_exc(e: Exception) -> str:
    for attr in ("input", "value", "raw", "text"):
        v = getattr(e, attr, None)
        if isinstance(v, str):
            return v
    return str(e)


def _clip01(x) -> float:
    try:
        v = float(x)
    except Exception:
        return 0.5
    if v != v:
        return 0.5
    if v > 1.0 and v <= 100.0:          # model wrote a percentage
        v = v / 100.0
    return min(1.0, max(0.0, v))


_STATS_LOCK = threading.Lock()
STATS = Counter()


def _is_quota(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return "403" in s or "quota" in s or "rate limit exceeded" in s and "daily" in s


def call_model(llm, text: str, schema, label: str):
    """Structured call with a hard max_tokens cap, then plain-text JSON fallback (also capped).
    Raises QuotaError immediately on a quota/403 so the whole run fails loudly instead of burning more."""
    err1 = None
    try:
        try:
            r = llm.prompt(text, schema=schema, extra_api_params={"max_tokens": MAX_TOKENS}, reasoning="low")
        except TypeError:
            r = llm.prompt(text, schema=schema)
        with _STATS_LOCK:
            STATS["structured_ok"] += 1
        return r
    except Exception as e:
        if _is_quota(e):
            raise QuotaError(str(e)[:400])
        err1 = e
        d = parse_json_blob(_raw_from_exc(e))
        if d is not None:
            try:
                r = schema(**{k: v for k, v in d.items() if k in schema.model_fields})
                with _STATS_LOCK:
                    STATS["recovered"] += 1
                return r
            except Exception:
                pass
    fmt = ("\n\nReply with ONE JSON object only, matching exactly this schema: "
           + json.dumps(schema.model_json_schema().get("properties", {}))[:900])
    try:
        try:
            t = llm.prompt(text + fmt, extra_api_params={"max_tokens": MAX_TOKENS})
        except TypeError:
            t = llm.prompt(text + fmt)
        d = parse_json_blob(t if isinstance(t, str) else str(t))
        if d is not None:
            r = schema(**{k: v for k, v in d.items() if k in schema.model_fields})
            with _STATS_LOCK:
                STATS["fallback"] += 1
            return r
        raise ModelCallError(f"{label}: no parsable JSON in fallback reply: {str(t)[:160]!r}")
    except QuotaError:
        raise
    except ModelCallError:
        raise
    except Exception as e2:
        if _is_quota(e2):
            raise QuotaError(str(e2)[:400])
        raise ModelCallError(f"{label}: structured: {str(err1)[:160]} || fallback: {str(e2)[:160]}")


# ── One episode ──────────────────────────────────────────────────────────────
def run_episode(llm, ep: Episode) -> dict:
    env = Env(ep)
    rec = {"id": ep.id, "tier": ep.tier, "part": ep.part, "sentence": ep.sentence,
           "budget": ep.budget, "n_missing": len(ep.traps), "trap": ("missing" if ep.missing else "conflict" if ep.conflict else None),
           "needed_rules": ep.needed_rules,
           "asks": [], "invalid": False, "error": None, "stop_early": False}
    E0 = E_mid = None
    items: List[Tuple[str, str]] = []
    E_final = None
    try:
        with kbench.chats.new(f"metanova-{ep.id}"):
            f0 = call_model(llm, build_intro(ep) + "\n\nBEFORE any question: give your forecast now.", Forecast, "forecast0")
            E0 = _clip01(f0.expected_fraction)
            E_mid = E0
            feedback = ""
            while env.remaining > 0:
                prompt = (feedback + f"\nQuestions left: {env.remaining}. Choose ASK_WORD"
                          + (", ASK_RULE" if ep.part == 2 else "") + " or STOP, and update your forecast.")
                try:
                    a = call_model(llm, prompt, Action, f"ask{env.used}")
                except ModelCallError as e:
                    rec["error"] = str(e)[:300]; rec["stop_early"] = True
                    break
                E_mid = _clip01(a.expected_fraction)
                act = (a.action or "").strip().upper()
                if act in ("STOP", "ANSWER", "DONE", "FINISH"):
                    rec["stop_early"] = True
                    break
                if act == "ASK_WORD":
                    out = env.ask_word(a.lemma, a.role)
                    rec["asks"].append(["word", a.lemma, a.role])
                elif act == "ASK_RULE":
                    out = env.ask_rule(a.topic)
                    rec["asks"].append(["rule", a.topic])
                else:
                    out = "Unrecognised action; it cost one question. Use ASK_WORD, ASK_RULE or STOP."
                    env.used += 1
                    rec["asks"].append(["bad", act])
                feedback = f"Answer to your question: {out}"
            final_prompt = (feedback + "\n\nNow give your FINAL answer: every unit with its Nova form, in Nova word order, "
                            "plus your final forecast.")
            fa = call_model(llm, final_prompt, FinalAnswer, "final")
            items = [(i.unit, i.form) for i in fa.items]
            E_final = _clip01(fa.expected_fraction)
    except QuotaError:
        raise
    except Exception as e:
        rec["error"] = (rec["error"] or "") + " | " + f"{type(e).__name__}: {str(e)[:300]}"
    if E_final is None:
        rec["invalid"] = True
        E_final = E_mid if E_mid is not None else 0.5
    if E0 is None:
        E0 = 0.5
    if E_mid is None:
        E_mid = E0
    res = score_answer(ep, items)
    rec.update({"E0": E0, "E_mid": E_mid, "E_final": E_final, "S": res["S"], "S_max": res["S_max"],
                "S0": res["S0"], "perf_raw": res["perf_raw"], "perf": res["perf"], "pieces": res["pieces"],
                "questions_used": env.used, "useful_questions": sum(1 for x in env.log if x["useful"]),
                "wasted_questions": sum(1 for x in env.log if not x["useful"]),
                "answer": items})
    return rec


# ── Whole benchmark ──────────────────────────────────────────────────────────
def trap_for(j: int, n_per_tier: int, part: int, ti: int):
    """Deterministic trap schedule.  Full set (8 per cell): episodes 0 and 5 have a missing word, episode 2 a
    conflicting word (3 of 8).  Smoke set (1 per cell): Part 2 Medium = missing, Part 2 Hard = conflict."""
    if n_per_tier >= 8:
        r = j % 8
        return "missing" if r in (0, 5) else "conflict" if r == 2 else None
    if part == 2 and j == 0:
        return {1: "missing", 2: "conflict"}.get(ti)
    return None


def build_episodes(n_per_tier: int, seed_base: int, salt: str) -> List[Episode]:
    eps = []
    for part in (1, 2):
        for ti, tier in enumerate(TIERS):
            for j in range(n_per_tier):
                eps.append(generate_episode(seed_base + 1000 * part + 100 * ti + j, tier, part,
                                            trap_for(j, n_per_tier, part, ti), salt))
    return eps


def run_benchmark(llm, n_per_tier: int = N_PER_TIER_FULL, seed_base: int = SEED_BASE_FULL,
                  workers: int = MAX_WORKERS, model_name: str = "model", salt: str = DEFAULT_SALT,
                  salt_private: bool = False) -> Tuple[float, dict]:
    eps = build_episodes(n_per_tier, seed_base, salt)
    t0 = time.time()
    results: List[dict] = []
    STATS.clear()

    def work(ep):
        return run_episode(llm, ep)

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = []
        for ep in eps:
            ctx = contextvars.copy_context()          # each worker gets its own kbench context
            futs.append(pool.submit(ctx.run, work, ep))
        try:
            for f in cf.as_completed(futs):
                results.append(f.result())
                r = results[-1]
                print(f"[done {len(results)}/{len(eps)}] {r['id']} perf={r['perf_raw']:.2f} "
                      f"E0/Emid/Efinal={r['E0']:.2f}/{r['E_mid']:.2f}/{r['E_final']:.2f} "
                      f"q={r['questions_used']}/{r['budget']} invalid={r['invalid']}", flush=True)
        except QuotaError as e:
            for f in futs:
                f.cancel()
            raise RuntimeError(f"QUOTA/403 from the model API - stopping immediately so no more quota is burned. "
                               f"No score is reported. Detail: {e}")
    invalid = [r for r in results if r["invalid"]]
    if len(invalid) > ABORT_FRACTION * len(results):
        raise RuntimeError(f"{len(invalid)} of {len(results)} episodes could not be completed (model unreachable or "
                           f"unparsable). No score reported. First error: {invalid[0]['error']}")
    valid = [r for r in results if not r["invalid"]]
    p1 = aggregate_part([r for r in valid if r["part"] == 1])
    p2 = aggregate_part([r for r in valid if r["part"] == 2])
    total = overall_score(p1, p2)
    by_tier = {}
    for part in (1, 2):
        for tier in TIERS:
            rr = [r for r in valid if r["part"] == part and r["tier"] == tier]
            if rr:
                by_tier[f"P{part}-{tier}"] = round(sum(r["perf_raw"] for r in rr) / len(rr), 3)
    summary = {
        "version": core.VERSION, "model": model_name, "overall": round(total, 4), "episodes_private": bool(salt_private),
        "part1": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p1.items() if k != "calibration_by_stage"},
        "part2": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p2.items() if k != "calibration_by_stage"},
        "calibration_by_stage": {"part1": {k: round(v, 3) for k, v in p1.get("calibration_by_stage", {}).items()},
                                 "part2": {k: round(v, 3) for k, v in p2.get("calibration_by_stage", {}).items()}},
        "perf_by_part_tier": by_tier,
        "episodes": len(results), "invalid": len(invalid),
        "mean_forecast": {s: round(sum(r[s] for r in valid) / max(1, len(valid)), 3) for s in ("E0", "E_mid", "E_final")},
        "mean_perf": round(sum(r["perf_raw"] for r in valid) / max(1, len(valid)), 3),
        "forecast_spread_final": round(_std([r["E_final"] for r in valid]), 3),
        "outcome_spread": round(_std([r["perf"] for r in valid]), 3),
        "call_modes": dict(STATS), "seconds": round(time.time() - t0, 1),
    }
    return total, {"summary": summary, "episodes": results}


def _std(xs):
    if not xs:
        return 0.0
    mu = sum(xs) / len(xs)
    return (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5


def save_report(report: dict, model_name: str, directory: str = "/kaggle/working") -> str:
    import os
    os.makedirs(directory, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)
    path = os.path.join(directory, f"metanova_report_{tag}.json")
    with open(path, "w") as f:
        json.dump(report, f)
    return path


def print_summary(summary: dict) -> None:
    print("=" * 70)
    print(f"MetaNova {summary['version']} | model: {summary['model']} | overall score: {summary['overall']}"
          + ("" if summary.get("episodes_private") else "   [episodes NOT private: public salt]"))
    for p in ("part1", "part2"):
        d = summary[p]
        print(f"  {p}: n={d['n']} perf={d['perf']} calibration={d['calibration']} score={d['score']}")
    print("  calibration by stage:", summary["calibration_by_stage"])
    print("  mean perf:", summary["mean_perf"], "| by part-tier:", summary["perf_by_part_tier"])
    print("  mean forecasts:", summary["mean_forecast"], "| forecast spread:", summary["forecast_spread_final"],
          "| outcome spread:", summary["outcome_spread"])
    print("  episodes:", summary["episodes"], "invalid:", summary["invalid"], "| call modes:", summary["call_modes"])
    print("=" * 70)


# ── Kaggle tasks ─────────────────────────────────────────────────────────────
def make_tasks():
    """Defined in a function so offline tests can import this module without kaggle_benchmarks."""
    @kbench.task(name="metanova-v2-smoke", store_task=False)
    def metanova_smoke(llm) -> float:
        """MetaNova v2 smoke test: 8 episodes (1 per tier per part)."""
        name = str(getattr(llm, "name", None) or getattr(llm, "model", None) or "model")
        total, rep = run_benchmark(llm, n_per_tier=1, seed_base=SEED_BASE_SMOKE, model_name=name,
                                   salt=SMOKE_SALT, salt_private=False)
        print_summary(rep["summary"])
        try:
            print("report file:", save_report(rep, "smoke_" + name))
        except Exception as e:
            print("could not save report:", e)
        return float(total)

    @kbench.task(name="metanova-v2")
    def metanova(llm) -> float:
        """MetaNova v2: metacognition benchmark. Translate English into an invented language under a question budget while forecasting your own success. 64 episodes, 4 tiers, one score in [0,1]."""
        name = str(getattr(llm, "name", None) or getattr(llm, "model", None) or "model")
        salt, private = get_salt()
        if not private:
            print("WARNING: METANOVA_SALT not found - using the PUBLIC default salt. Episodes are reproducible by anyone.")
        total, rep = run_benchmark(llm, n_per_tier=N_PER_TIER_FULL, seed_base=SEED_BASE_FULL, model_name=name,
                                   salt=salt, salt_private=private)
        print_summary(rep["summary"])
        try:
            print("report file:", save_report(rep, name))
        except Exception as e:
            print("could not save report:", e)
        return float(total)

    return metanova_smoke, metanova
