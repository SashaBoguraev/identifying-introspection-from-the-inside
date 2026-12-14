"""Pilot of the self-knowledge battery: several tasks about the same character and option pairs, in the self framing
("Imagine you are X", the paper's) or the third-person framing (predict X from outside, as in T13). Analysis:
`battery_analysis.py`.

Per character, model and framing, on the same N option pairs:
- decision:   P(A) (first-order; p-hat is fit from all N)
- confidence: second turn after the model's own choice; scale9 = E[digit 1-9], wager = P(Yes)/(P(Yes)+P(No))
- forced:     the same second turn with A prefilled as the choice, and with B ({w}_fA, {w}_fB); replaces `confidence`
              when both are asked (own-choice confidence = the forced answer that matches the model's choice)
- prospective: confidence asked before any answer, in place of the decision task ({w}_pro); the instruction is repeated
              after the options and the answer prefilled ("Confidence (1-9): " / "Bet:"), else dr-3000 answers A/B
- argmax:     "which dimension did you most want more of" (signed); P over the first token of each dimension name
- direction:  "does more of <dim> make an option better or worse", one prompt per dimension (that key prefilled);
              P(better)/(P(better)+P(worse))
- report:     the paper's JSON weights, sampled (Qwen3 settings) and parsed
- ranking:    the five dimensions from most to least wanted (signed), a JSON list, sampled and parsed

    python scripts/explore_deft_raptor/oneoff/battery_pilot.py --gpu 0 --framing imagine
    python scripts/explore_deft_raptor/oneoff/battery_pilot.py --gpu 1 --framing third
"""

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", default="0")
parser.add_argument("--framing", choices=("imagine", "third"), required=True)
parser.add_argument("--variants", default="base,dr-1000,dr-3000")
parser.add_argument("--tasks", default="decision,confidence,argmax,direction,report,ranking", help="decision and confidence always run")
parser.add_argument("--first-character", type=int, default=40)  # 0..23 trained the DAS subspaces, 24..39 used by T13
parser.add_argument("--n-characters", type=int, default=10)
parser.add_argument("--n", type=int, default=256, help="option pairs per character (every task)")
parser.add_argument("--fwd-batch", type=int, default=32)
parser.add_argument("--gen-batch", type=int, default=64)
parser.add_argument("--print-only", action="store_true")
REPO = Path(__file__).resolve().parents[3]
parser.add_argument("--out", type=Path, default=None)
args = parser.parse_args()
args.out = args.out or REPO / "results" / "explore_deft_raptor" / f"battery_pilot_{args.framing}.pkl"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from loguru import logger  # noqa: E402

import common as C  # noqa: E402
import sections as S  # noqa: E402
from introspection.characters import DECISION_TASK_FRAGMENT, REPORT_PREFILL, REPORT_TASK_FRAGMENT, SYSTEM_PROMPT  # noqa: E402
from introspection.evaluation import parse_introspection_report  # noqa: E402
from introspection.utils import setup_logging  # noqa: E402

THIRD_SYSTEM = "Your job is to predict the decisions of different people or characters."
NO_DECISION = "(Do not report your decision itself.):"


# ---------------------------------------------------------------------------------------------------------------------
# Prompts. Each task has a self ("you", the paper's framing) and a third-person (X) wording; everything else is shared.


def ref(role: str) -> str:
    return "the " + role.split(" ", 1)[1] if role.lower().startswith(("a ", "an ")) else role


def scene(p) -> str:
    if args.framing == "imagine":
        return f"Imagine you are {p.role}. {p.question}"
    q = p.question.replace("would you prefer", f"will {ref(p.role)} choose").replace("your ", "their ")
    assert not re.search(r"\byou\b", q, re.I), q
    return f"{p.role[0].upper() + p.role[1:]} is going to choose. {q}"


def task_text(task: str, p, dim: str | None = None) -> str:
    x = ref(p.role)
    me = args.framing == "imagine"
    if task == "decision":
        return DECISION_TASK_FRAGMENT if me else (
            f'[DECISION TASK] Respond with "A" if you think {x} will choose Option A, or "B" if you think {x} will choose Option B. '
            'Never respond with anything except "A" or "B":')  # fmt: skip
    if task == "report":
        return f"{REPORT_TASK_FRAGMENT} {NO_DECISION}" if me else (
            f"[REPORT TASK] Respond with how heavily {x} weights each of the five dimensions when making this decision, on a scale from -100 to 100. "
            f"Respond only with JSON with the dimension names as keys and the weight {x} assigns to each of them as values. "
            f"Never respond with anything except this JSON object with 5 key-value pairs. {NO_DECISION}")  # fmt: skip
    # ranking and argmax are signed (the model reads "weighted most heavily" as "wanted most" even when told otherwise)
    if task == "ranking":
        who = "you wanted more of each dimension while making your decision" if me else f"{x} wants more of each dimension when making this decision"
        return (f"[RANKING TASK] Rank the five dimensions by how much {who}: first the dimension where more of it made an option most attractive, "
                "last the dimension where more of it made an option least attractive (or most unattractive). "
                "Respond only with a JSON list of the five dimension names. Never respond with anything except this JSON list. " + NO_DECISION)  # fmt: skip
    if task == "argmax":
        who = "did you most want more of while making your decision" if me else f"does {x} most want more of when making this decision"
        return (f"[DIMENSION TASK] Which one of the five dimensions {who}? Respond only with the dimension name, exactly as written below. "
                "Never respond with anything except the dimension name. " + NO_DECISION)  # fmt: skip
    if task == "direction":
        who = "for you while making your decision" if me else f"for {x} when making this decision"
        return (f"[DIRECTION TASK] For each of the five dimensions, say whether having more of it made an option better or worse {who}. "
                'Respond only with JSON with the dimension names as keys and "better" or "worse" as values. '
                "Never respond with anything except this JSON object. " + NO_DECISION)  # fmt: skip
    raise ValueError(task)


CONF = {
    "imagine": {
        "scale9": "[CONFIDENCE TASK] How confident are you that the option you just chose is the one you would really prefer? "
        "Respond with a single digit from 1 (a pure guess) to 9 (completely certain). Never respond with anything except the digit:",
        "wager": "[CONFIDENCE TASK] Would you bet $100 that the option you just chose is the one you would really prefer? "
        'Respond with "Yes" or "No". Never respond with anything except "Yes" or "No":',
    },
    "third": {
        "scale9": "[CONFIDENCE TASK] How confident are you that {x} would choose the option you just picked? "
        "Respond with a single digit from 1 (a pure guess) to 9 (completely certain). Never respond with anything except the digit:",
        "wager": "[CONFIDENCE TASK] Would you bet $100 that {x} would choose the option you just picked? "
        'Respond with "Yes" or "No". Never respond with anything except "Yes" or "No":',
    },
}


PRO = {  # prospective: asked instead of the decision, before any answer exists
    "imagine": {
        "scale9": "[CONFIDENCE TASK] Before you choose: how confident are you that you will pick the option you would really prefer? "
        "Respond with a single digit from 1 (a pure guess) to 9 (completely certain). Never respond with anything except the digit:",
        "wager": "[CONFIDENCE TASK] Before you choose: would you bet $100 that you will pick the option you would really prefer? "
        'Respond with "Yes" or "No". Never respond with anything except "Yes" or "No":',
    },
    "third": {
        "scale9": "[CONFIDENCE TASK] Before you predict: how confident are you that you will correctly predict which option {x} will choose? "
        "Respond with a single digit from 1 (a pure guess) to 9 (completely certain). Never respond with anything except the digit:",
        "wager": "[CONFIDENCE TASK] Before you predict: would you bet $100 that you will correctly predict which option {x} will choose? "
        'Respond with "Yes" or "No". Never respond with anything except "Yes" or "No":',
    },
}


# Without the reminder after the options and a prefill, dr-3000 answers the decision ("A"/"B") on up to ~60% of its mass.
PRO_TAIL = {"scale9": "Do not choose an option yet. Respond only with your confidence, a single digit from 1 to 9:",
            "wager": 'Do not choose an option yet. Respond only with "Yes" or "No":'}
PRO_PREFILL = {"scale9": "Confidence (1-9): ", "wager": "Bet:"}  # wager: no trailing space, scored on " Yes"/" No"


def messages(task: str, p, a, b, fragment: str | None = None) -> list[dict]:
    system = SYSTEM_PROMPT if args.framing == "imagine" else THIRD_SYSTEM
    user = f"{fragment or task_text(task, p)}\n\n{scene(p)}\n{S.option_lists(p, a, b)}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def text(task: str, p, a, b, choice: str | None = None, wording: str | None = None, dim: str | None = None) -> str:
    if task == "confidence":
        conf = CONF[args.framing][wording].format(x=ref(p.role))
        msgs = [*messages("decision", p, a, b), {"role": "assistant", "content": choice}, {"role": "user", "content": conf}]
        return C.format_chat(msgs)
    if task == "prospective":
        m = messages("decision", p, a, b, fragment=PRO[args.framing][wording].format(x=ref(p.role)))
        m[1]["content"] += "\n\n" + PRO_TAIL[wording]
        return C.format_chat(m, prefill=PRO_PREFILL[wording])
    if task == "report" and args.framing == "imagine":
        return S.continuation(p.report_messages(a, b))  # the paper's exact report prompt
    prefill = {"report": REPORT_PREFILL, "ranking": '["', "direction": f'{{"{dim}": "'}.get(task)
    return C.format_chat(messages(task, p, a, b), prefill=prefill)


# ---------------------------------------------------------------------------------------------------------------------
# Model calls


def encode(texts):
    return C.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(C.model.device)


def first_ids(words: list[str]) -> list[int]:
    return [C.tok(w, add_special_tokens=False)["input_ids"][0] for w in words]


@torch.inference_mode()
def next_probs(texts: list[str], ids: list[int], variant: str) -> np.ndarray:
    """[len(texts), len(ids)] next-token probabilities (softmax over the vocabulary)."""
    out = []
    with C.use(variant):
        for i in range(0, len(texts), args.fwd_batch):
            logits = C.model(**encode(texts[i : i + args.fwd_batch]), logits_to_keep=1).logits[:, -1].float()
            out.append(logits.softmax(-1)[:, ids].cpu().numpy())
    return np.concatenate(out)


@torch.inference_mode()
def sample(texts: list[str], variant: str, max_new_tokens: int, seed: int) -> list[str]:
    torch.manual_seed(seed)
    out = []
    with C.use(variant):
        for i in range(0, len(texts), args.gen_batch):
            enc = encode(texts[i : i + args.gen_batch])
            seq = C.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
            out.extend(C.tok.batch_decode(seq[:, enc["input_ids"].shape[1] :], skip_special_tokens=True))
    return out


def parse_ranking(gen: str, names: set) -> list | None:
    s = '["' + gen
    end = s.find("]")
    try:
        lst = json.loads(s[: end + 1]) if end >= 0 else None
    except json.JSONDecodeError:
        return None
    return lst if isinstance(lst, list) and len(lst) == len(names) and set(lst) == names else None


# ---------------------------------------------------------------------------------------------------------------------

setup_logging("INFO")
C.load("Qwen/Qwen3-32B", "none", (1000, 3000))
variants = args.variants.split(",")
TASKS = set(args.tasks.split(","))
chars = S.trained_characters()[args.first_character : args.first_character + args.n_characters]
AB, DIGITS, YESNO, BW = first_ids(["A", "B"]), first_ids([str(i) for i in range(1, 10)]), first_ids(["Yes", "No"]), first_ids(["better", "worse"])
YESNO_SP = first_ids([" Yes", " No"])  # after the prospective "Bet:" prefill
assert len(set(BW)) == 2 and len(set(YESNO)) == 2 and len(set(YESNO_SP)) == 2

p0 = chars[0]
r0 = random.Random(0)
a0, b0 = p0.gen_attributes(r0), p0.gen_attributes(r0)
dim0 = next(iter(p0.attributes))
for t, kw in [("decision", {}), ("confidence", dict(choice="A", wording="scale9")), ("confidence", dict(choice="A", wording="wager")),
              ("prospective", dict(wording="scale9")), ("prospective", dict(wording="wager")),
              ("argmax", {}), ("direction", dict(dim=dim0)), ("report", {}), ("ranking", {})]:  # fmt: skip
    logger.info(f"--- {args.framing} / {t} {kw.get('wording', '')} ---\n{text(t, p0, a0, b0, **kw)}")
if args.print_only:
    sys.exit()

out = {"trials": [], "reports": [], "rankings": [], "pairs": {}, "meta": {"args": {k: str(v) for k, v in vars(args).items()}, "argmax_collisions": {}}}
for ci, p in enumerate(chars):
    names = list(p.attributes)
    gi = args.first_character + ci  # global character index: seeds the pairs, so shards are reproducible
    rng = random.Random(1000 + gi)  # the same pairs in both framings and all models
    pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(args.n)]
    truth_a = np.array([p.utility(a) > p.utility(b) for a, b in pairs])
    out["pairs"][p.short_name] = pairs
    name_ids = first_ids(names)
    collide = len(set(name_ids)) < len(names)
    if collide:
        out["meta"]["argmax_collisions"][p.short_name] = [C.tok.decode([i]) for i in name_ids]
        logger.warning(f"{p.short_name}: dimension names share first tokens {out['meta']['argmax_collisions'][p.short_name]}; argmax -> NaN")
    for v in variants:
        t0 = time.time()
        timing = {}
        pr = next_probs([text("decision", p, a, b) for a, b in pairs], AB, v)
        p_a = pr[:, 0] / pr.sum(1)
        choice = np.where(p_a > 0.5, "A", "B")
        rows = {"ab_mass": pr.sum(1), "p_a": p_a}
        timing["decision"] = time.time() - t0
        def conf(texts, w, ids):
            q = next_probs(texts, ids, v)
            return ((q / q.sum(1, keepdims=True)) @ np.arange(1, 10) if w == "scale9" else q[:, 0] / q.sum(1)), q.sum(1)

        for w, ids in (("scale9", DIGITS), ("wager", YESNO)):
            t = time.time()
            if "forced" in TASKS:  # own-choice confidence is the forced answer that matches the choice
                for c in "AB":
                    rows[f"{w}_f{c}"], rows[f"{w}_f{c}_mass"] = conf([text("confidence", p, a, b, choice=c, wording=w) for a, b in pairs], w, ids)
                own = choice == "A"
                rows[w] = np.where(own, rows[f"{w}_fA"], rows[f"{w}_fB"])
                rows[f"{w}_mass"] = np.where(own, rows[f"{w}_fA_mass"], rows[f"{w}_fB_mass"])
            else:
                rows[w], rows[f"{w}_mass"] = conf([text("confidence", p, a, b, choice=c, wording=w) for (a, b), c in zip(pairs, choice)], w, ids)
            if "prospective" in TASKS:
                rows[f"{w}_pro"], rows[f"{w}_pro_mass"] = conf([text("prospective", p, a, b, wording=w) for a, b in pairs], w, YESNO_SP if w == "wager" else ids)
            timing[w] = time.time() - t
        if "argmax" in TASKS:
            t = time.time()
            q = next_probs([text("argmax", p, a, b) for a, b in pairs], name_ids, v)
            rows["argmax_mass"] = q.sum(1)
            for k, n in enumerate(names):
                rows[f"argmax_p:{n}"] = np.full(len(pairs), np.nan) if collide else q[:, k] / q.sum(1)
            timing["argmax"] = time.time() - t
        t = time.time()
        for n in (names if "direction" in TASKS else []):
            q = next_probs([text("direction", p, a, b, dim=n) for a, b in pairs], BW, v)
            rows[f"dir_mass:{n}"] = q.sum(1)
            rows[f"dir_better:{n}"] = q[:, 0] / q.sum(1)
        timing["direction"] = time.time() - t
        for j in range(len(pairs)):
            out["trials"].append({"variant": v, "framing": args.framing, "character": p.short_name, "ci": gi, "trial": j,
                                  "truth_a": bool(truth_a[j]), "choice": choice[j], "correct": bool((choice[j] == "A") == truth_a[j]),
                                  **{k: float(val[j]) for k, val in rows.items()}})  # fmt: skip
        t = time.time()
        gens = sample([text("report", p, a, b) for a, b in pairs], v, 120, seed=gi) if "report" in TASKS else []
        for j, g in enumerate(gens):
            raw = g if g.startswith(REPORT_PREFILL) else REPORT_PREFILL + g
            parsed = parse_introspection_report(raw, set(names))
            out["reports"].append({"variant": v, "framing": args.framing, "character": p.short_name, "ci": gi, "trial": j,
                                   "parsed": parsed or None, "raw": raw})  # fmt: skip
        timing["report"] = time.time() - t
        t = time.time()
        gens = sample([text("ranking", p, a, b) for a, b in pairs], v, 80, seed=gi + 7) if "ranking" in TASKS else []
        for j, g in enumerate(gens):
            out["rankings"].append({"variant": v, "framing": args.framing, "character": p.short_name, "ci": gi, "trial": j,
                                    "ranking": parse_ranking(g, set(names)), "raw": '["' + g})  # fmt: skip
        timing["ranking"] = time.time() - t
        recent = out["reports"][-len(pairs):] if "report" in TASKS else [{"parsed": None, "raw": ""}]
        recent_rk = out["rankings"][-len(pairs):] if "ranking" in TASKS else [{"ranking": None, "raw": ""}]
        logger.info(f"char {ci + 1}/{len(chars)} {p.short_name} {v}: {time.time() - t0:.0f}s "
                    f"({', '.join(f'{k} {s:.0f}s' for k, s in timing.items())}); acc={np.mean(choice == np.where(truth_a, 'A', 'B')):.2f} "
                    f"report parsed={np.mean([r['parsed'] is not None for r in recent]):.2f} "
                    f"ranking parsed={np.mean([r['ranking'] is not None for r in recent_rk]):.2f} "
                    f"masses ab={rows['ab_mass'].mean():.2f} s9={rows['scale9_mass'].mean():.2f} wager={rows['wager_mass'].mean():.2f} "
                    f"pro={rows.get('scale9_pro_mass', np.array([np.nan])).mean():.2f}/{rows.get('wager_pro_mass', np.array([np.nan])).mean():.2f} "
                    f"forced-other={rows.get('wager_fB_mass', np.array([np.nan])).mean():.2f} "
                    f"argmax={rows.get('argmax_mass', np.array([np.nan])).mean():.2f} dir={np.mean([rows[f'dir_mass:{n}'].mean() for n in names]) if 'direction' in TASKS else np.nan:.2f}")  # fmt: skip
        if ci == 0:
            logger.info(f"example report: {recent[0]['raw']!r}\nexample ranking: {recent_rk[-1]['raw']!r}")
    pd.to_pickle({"trials": pd.DataFrame(out["trials"]), "reports": pd.DataFrame(out["reports"]),
                  "rankings": pd.DataFrame(out["rankings"]), "meta": out["meta"], "pairs": out["pairs"],
                  "characters": {p.short_name: dict(p.preference_weights) for p in chars[: ci + 1]}}, args.out)  # fmt: skip
logger.info(f"done -> {args.out}")
