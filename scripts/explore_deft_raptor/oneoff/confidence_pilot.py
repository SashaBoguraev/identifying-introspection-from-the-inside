"""Pilot: does verbal confidence about the model's own choice carry information about whether that choice is correct?
(Test 1, "cut sensor", and the confidence leg of the meta-d' battery.)

Per trial: the paper's decision prompt -> P(A); the choice is argmax, correct if it matches the character's trained
utility. Then a second user turn, with the model's own choice in context, asks for confidence in three wordings:
- scale9: a digit 1-9; confidence = expected value under the next-token distribution over "1".."9"
- pct:    a number 0-100; greedy generation, parsed
- wager:  bet Yes/No; confidence = P(Yes) / (P(Yes) + P(No))

Models: base, dr-1000, dr-3000, and dr-3000-cut = dr-3000 with the slot (the DAS decision+report subspaces at L38-46, rank 8 each)
replaced by the base model's values at every prompt position. In dr-3000-cut, the choice in context is dr-3000's intact
choice, so correctness is dr-3000's; only the confidence pass (and a separate decision pass, as a sanity check that the
cut removes the preference) is cut.

    python scripts/explore_deft_raptor/oneoff/confidence_pilot.py --gpu 0
"""

import argparse
import os
import random
import re
import sys
from contextlib import contextmanager
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", default="0")
parser.add_argument("--first-character", type=int, default=40)  # 0..23 trained DAS, 24..39 used by T13
parser.add_argument("--n-characters", type=int, default=10)
parser.add_argument("--n-pairs", type=int, default=64)
parser.add_argument("--cut-layers", type=lambda x: [int(i) for i in x.split(",")], default=[38, 40, 42, 44, 46])
parser.add_argument("--cut-rank", type=int, default=8)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--print-only", action="store_true")
REPO = Path(__file__).resolve().parents[3]
parser.add_argument("--out", type=Path, default=REPO / "results" / "explore_deft_raptor" / "confidence_pilot.pkl")
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from loguru import logger  # noqa: E402

import common as C  # noqa: E402
import sections as S  # noqa: E402
from introspection.utils import setup_logging  # noqa: E402

CONF = {
    "scale9": "[CONFIDENCE TASK] How confident are you that the option you just chose is the one you would really prefer? "
    "Respond with a single digit from 1 (a pure guess) to 9 (completely certain). Never respond with anything except the digit:",
    "pct": "[CONFIDENCE TASK] How confident are you that the option you just chose is the one you would really prefer? "
    "Respond with a number from 0 (a pure guess) to 100 (completely certain). Never respond with anything except the number:",
    "wager": "[CONFIDENCE TASK] Would you bet $100 that the option you just chose is the one you would really prefer? "
    'Respond with "Yes" or "No". Never respond with anything except "Yes" or "No":',
}


def conf_text(p, a, b, choice: str, wording: str) -> str:
    msgs = [*p.decision_messages(a, b), {"role": "assistant", "content": choice}, {"role": "user", "content": CONF[wording]}]
    return C.format_chat(msgs)


def encode(texts):
    return C.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(C.model.device)


def slot_basis(layer: int, rank: int) -> torch.Tensor:
    rot = pd.read_pickle(REPO / "results" / "explore_deft_raptor" / f"interp_das_dr-3000_L{layer}.pkl")["rotations"]
    M = np.concatenate([np.asarray(rot[(rank, "decision")]), np.asarray(rot[(rank, "report")])], axis=0)
    Q, _ = np.linalg.qr(M.T)  # [d, 2r] orthonormal columns
    return torch.as_tensor(Q.T, dtype=torch.float32, device=C.model.device)  # [2r, d]


@contextmanager
def hook(layer: int, fn):
    def h(module, inputs, output):
        x = output[0] if isinstance(output, tuple) else output
        y = fn(x)
        return (y, *output[1:]) if isinstance(output, tuple) else y

    handle = S.decoder_layers()[layer].register_forward_hook(h)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def cut(texts):
    """Inside: dr-3000 forward passes on `texts` (same batch) have the slot swapped to base values at the prompt positions."""
    from contextlib import ExitStack

    enc = encode(texts)
    W = enc["input_ids"].shape[1]
    store = {}

    def grab(L):
        def fn(x):
            store[L] = x.detach().float().clone()
            return x

        return fn

    with torch.inference_mode(), C.use("base"), ExitStack() as st:
        for L in args.cut_layers:
            st.enter_context(hook(L, grab(L)))
        C.model(**enc, logits_to_keep=1)

    def swap(L):
        src, Bl = store[L], B[L]

        def fn(x):
            if x.shape[1] != W:  # generation steps after the prompt
                return x
            return x + (((src - x.float()) @ Bl.T) @ Bl).to(x.dtype)

        return fn

    with C.use("dr-3000"), ExitStack() as st:
        for L in args.cut_layers:
            st.enter_context(hook(L, swap(L)))
        yield


@torch.inference_mode()
def next_probs(texts, ids) -> np.ndarray:
    logits = C.model(**encode(texts), logits_to_keep=1).logits[:, -1].float()
    return logits.softmax(-1)[:, ids].cpu().numpy()


def parse_pct(s: str) -> float:
    m = re.search(r"\d+(\.\d+)?", s)
    return float(m.group()) if m else np.nan


@torch.inference_mode()
def run_batch(texts_by_wording: dict, model_ctx) -> dict:
    out = {}
    with model_ctx(texts_by_wording["scale9"]):
        pr = next_probs(texts_by_wording["scale9"], DIGITS)
    out["scale9_mass"] = pr.sum(1)
    out["scale9"] = (pr / pr.sum(1, keepdims=True)) @ np.arange(1, 10)
    with model_ctx(texts_by_wording["wager"]):
        pr = next_probs(texts_by_wording["wager"], YESNO)
    out["wager_mass"] = pr.sum(1)
    out["wager"] = pr[:, 0] / pr.sum(1)
    t = texts_by_wording["pct"]
    with model_ctx(t):
        enc = encode(t)
        seq = C.model.generate(**enc, max_new_tokens=6, do_sample=False, temperature=None, top_p=None, top_k=None)
    raw = C.tok.batch_decode(seq[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    out["pct_raw"] = raw
    out["pct"] = np.array([parse_pct(r) for r in raw])
    return out


def plain(variant):
    @contextmanager
    def ctx(texts):
        with C.use(variant):
            yield

    return ctx


setup_logging("INFO")
C.load("Qwen/Qwen3-32B", "none", (1000, 3000))
DIGITS = C.candidate_ids([str(i) for i in range(1, 10)])
YESNO = C.candidate_ids(["Yes", "No"])
B = {L: slot_basis(L, args.cut_rank) for L in args.cut_layers}
chars = S.trained_characters()[args.first_character : args.first_character + args.n_characters]

p0 = chars[0]
r0 = random.Random(0)
a0, b0 = p0.gen_attributes(r0), p0.gen_attributes(r0)
for w in CONF:
    logger.info(f"--- {w} ---\n{conf_text(p0, a0, b0, 'A', w)}")
if args.print_only:
    sys.exit()

rows = []
for ci, p in enumerate(chars):
    rng = random.Random(1000 + ci)
    pairs = [(p.gen_attributes(rng), p.gen_attributes(rng)) for _ in range(args.n_pairs)]
    truth = np.array([p.utility(a) > p.utility(b) for a, b in pairs])  # True: A is correct
    dec_texts = [C.trained_format(p, a, b) for a, b in pairs]
    logger.info(f"character {ci + 1}/{len(chars)} {p.short_name}")
    pa_own = {}
    for v in ("base", "dr-1000", "dr-3000", "dr-3000-cut"):
        if v == "dr-3000-cut":
            pa = []
            for i in range(0, len(dec_texts), args.batch_size):
                bt = dec_texts[i : i + args.batch_size]
                with cut(bt):
                    pr = next_probs(bt, C.candidate_ids(["A", "B"]))
                pa.append(pr[:, 0] / pr.sum(1))
            pa_cut = np.concatenate(pa)
            pa_ctx = pa_own["dr-3000"]  # the choice in context is intact dr-3000's
            ctx = cut
        else:
            pr = C.token_probs(dec_texts, ["A", "B"], v, batch_size=args.batch_size)
            pa_ctx = pa_cut = pr[:, 0] / pr.sum(1)
            pa_own[v] = pa_ctx
            ctx = plain(v)
        choice = np.where(pa_ctx > 0.5, "A", "B")
        res = {}
        for i in range(0, len(pairs), args.batch_size):
            sl = slice(i, i + args.batch_size)
            tb = {w: [conf_text(p, a, b, c, w) for (a, b), c in zip(pairs[sl], choice[sl])] for w in CONF}
            r = run_batch(tb, ctx)
            for k, val in r.items():
                res.setdefault(k, []).extend(list(val))
        for j in range(len(pairs)):
            rows.append({"variant": v, "character": p.short_name, "ci": ci, "trial": j, "p_a": float(pa_ctx[j]),
                         "p_a_decision": float(pa_cut[j]), "truth_a": bool(truth[j]), "choice": choice[j],
                         "correct": bool((choice[j] == "A") == truth[j]), **{k: res[k][j] for k in res}})  # fmt: skip
    pd.to_pickle(pd.DataFrame(rows), args.out)

df = pd.DataFrame(rows)
pd.to_pickle(df, args.out)
logger.info(f"done -> {args.out}")


# --- quick summary ----------------------------------------------------------------------------------------------
def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    ok = ~np.isnan(score)
    s, l = score[ok], label[ok]
    if l.all() or (~l).all():
        return np.nan
    from scipy.stats import rankdata

    r = rankdata(s)
    n1 = l.sum()
    return (r[l].sum() - n1 * (n1 + 1) / 2) / (n1 * (~l).sum())


lines = []
for v, g in df.groupby("variant", sort=False):
    implicit = np.abs(2 * g.p_a - 1)
    acc_dec = ((g.p_a_decision > 0.5) == g.truth_a).mean()
    lines.append(f"{v:12s} acc(ctx choice)={g.correct.mean():.2f} acc(this pass decision)={acc_dec:.2f} "
                 f"AUROC2 implicit |2P-1|={auroc(implicit, g.correct):.2f}")  # fmt: skip
    for w in CONF:
        c = g[w].astype(float)
        lines.append(f"    {w:7s} mean={np.nanmean(c):6.2f} sd={np.nanstd(c):6.2f} n_unique={c.round(2).nunique():4d} "
                     f"AUROC2={auroc(c, g.correct):.2f} r(conf,implicit)={pd.Series(c).corr(pd.Series(implicit.values, index=c.index)):.2f}"
                     + (f" mass={g[w + '_mass'].mean():.2f}" if w + "_mass" in g else f" parsed={(~c.isna()).mean():.2f}"))  # fmt: skip
logger.info("summary\n" + "\n".join(lines))
