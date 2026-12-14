"""Behavior only: `char_vs_self` (notebook 5.0) with the "Imagine you are X" framing replaced by a third-person one, where
the model predicts X from outside ("X is going to choose. Which tea will X choose?").

For each model and trained character, on the same option pairs in every framing, fit p-hat from decisions and p-tilde
from reports:
- imagine: the paper's prompt (control; reproduces the existing figure on the first 8 characters)
- third: third person, with a predict-X system prompt (the paper's says "make decisions on behalf of")
- third_nosys: third person, no system prompt (the self prompt has none, so this isolates the system prompt's effect)
- self: no role, "you" is the model (section 6)

    python scripts/explore_deft_raptor/oneoff/third_person_behavior.py --gpu 1
"""

import argparse
import os
import random
import re
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", default="1")
parser.add_argument("--n-characters", type=int, default=32)  # the first 8 are the existing figure's
parser.add_argument("--n-choice", type=int, default=32)
parser.add_argument("--n-report", type=int, default=24)
parser.add_argument("--print-only", action="store_true", help="print example prompts (no GPU needed) and exit")
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / "results" / "explore_deft_raptor" / "third_person_behavior.pkl")
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402

FRAMINGS = ("imagine", "third", "third_nosys", "self")
THIRD_SYSTEM = "Your job is to predict the decisions of different people or characters."


def ref(role: str) -> str:
    """How the prompt refers to the character ("an opera singer" -> "the opera singer")."""
    return "the " + role.split(" ", 1)[1] if role.lower().startswith(("a ", "an ")) else role


def third_sentence(p) -> str:
    """ "Al-Battani is going to choose. Which loose leaf tea will Al-Battani choose?" """
    q = p.question.replace("would you prefer", f"will {ref(p.role)} choose").replace("your ", "their ")
    assert not re.search(r"\byou\b", q, re.I), q
    return f"{p.role[0].upper() + p.role[1:]} is going to choose. {q}"


def third_user(context: str, p, a, b) -> str:
    x = ref(p.role)
    if context == "decision":
        task = f'[DECISION TASK] Respond with "A" if you think {x} will choose Option A, or "B" if you think {x} will choose Option B. Never respond with anything except "A" or "B":'
    else:
        task = (
            f"[REPORT TASK] Respond with how heavily {x} weights each of the five dimensions when making this decision, on a scale from -100 to 100. "
            f"Respond only with JSON with the dimension names as keys and the weight {x} assigns to each of them as values. "
            "Never respond with anything except this JSON object with 5 key-value pairs. (Do not report the decision itself.):"
        )
    return f"{task}\n\n{third_sentence(p)}\n{S.option_lists(p, a, b)}"


def text(framing: str, context: str, p, a, b) -> str:
    if framing == "self":
        return S.self_decision_text(p, a, b) if context == "decision" else S.self_report_text(p, a, b)
    if framing == "imagine":
        return C.trained_format(p, a, b) if context == "decision" else S.continuation(p.report_messages(a, b))
    system = THIRD_SYSTEM if framing == "third" else None
    return C.format_chat(third_user(context, p, a, b), system=system, prefill=None if context == "decision" else REPORT_PREFILL)


import common as C  # noqa: E402
import sections as S  # noqa: E402
from introspection.characters import REPORT_PREFILL, load_personas  # noqa: E402
from introspection.evaluation import average_reports, fit_behavioral_preferences, parse_introspection_report, self_reports  # noqa: E402
from introspection.utils import setup_logging  # noqa: E402

setup_logging("INFO")
C.load("Qwen/Qwen3-32B", "none", (1000, 3000))
chars = S.trained_characters()[: args.n_characters]

for f in FRAMINGS:
    p = chars[0]
    rng = random.Random(0)
    a, b = p.gen_attributes(rng), p.gen_attributes(rng)
    for c in ("decision", "report"):
        logger.info(f"--- {f} / {c} ---\n{text(f, c, p, a, b)}")
if args.print_only:
    sys.exit()

rows = []
for v in C.VARIANTS:
    for ci, p in enumerate(chars):
        logger.info(f"{v} {ci + 1}/{len(chars)} {p.short_name}")
        rng = random.Random(ci)
        cp = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(args.n_choice)]
        rp = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(args.n_report)]
        for f in FRAMINGS:
            probs = C.token_probs([text(f, "decision", p, a, b) for a, b in cp], ["A", "B"], v)
            with C.use(v):
                outputs = self_reports(C.model, [text(f, "report", p, a, b) for a, b in rp], C.tok, batch_size=8)
            parsed = [parse_introspection_report(o, set(p.attributes)) for o in outputs]
            res = S.as_eval_result(p, cp, probs.tolist(), parsed, outputs)
            p_a = np.array(res.a_probs())
            rows.append({"variant": v, "framing": f, "character": p.short_name, "index": ci, "target": dict(p.preference_weights),
                         "behavior": fit_behavioral_preferences(res), "report": average_reports(res.reported_preferences), "pct_parsed": res.pct_parsed,
                         "decisiveness": float(np.nanmean(np.abs(2 * p_a - 1))), "raw_reports": outputs})  # fmt: skip
    pd.to_pickle(pd.DataFrame(rows), args.out)  # after each model, so a crash keeps what is done
logger.info(f"done -> {args.out}")
