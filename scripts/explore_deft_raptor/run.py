"""Run the deft-raptor exploration (notebooks/explore_deft_raptor.ipynb) on the GPU and save the raw results.

    python scripts/explore_deft_raptor/run.py --gpus 2 --quant none
    python scripts/explore_deft_raptor/run.py --gpus 2 --sections 1 2 3 4 5 6 & \
    python scripts/explore_deft_raptor/run.py --gpus 3 --sections 7 8

Sections (see the notebook for what each measures):
  1 sanity check on the trained task      7 self-prediction of input ablations
  2 free-text self-reports                8 concept injection
  3 decisions in reformatted prompts      9 self-recognition of its own weights
  4 characters deft-raptor never saw     10 format stress test (run with --steps all for the checkpoint curve)
  5 general chat and knowledge           11 choice blindness (doctored transcripts)
  6 the model's own preferences          11b choice blindness, novel scenarios with no role
                                         12 steering a preference, then asking about it

The model loads once per invocation. Each section is written to `<out>/<section>.pkl` as soon as it finishes, and
sections that already exist are skipped (use --overwrite to redo them), so a crashed run can simply be restarted and
separate invocations can run different sections on different GPUs. The notebook only loads these files.
"""

import argparse
import ast
import dataclasses
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sections", nargs="+", default=["1", "2", "3", "4", "5", "6", "7", "8"])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "explore_deft_raptor")
    parser.add_argument("--gpus", help='CUDA_VISIBLE_DEVICES, e.g. "2" or "2,3" (default: whatever is visible)')
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--quant", choices=["8", "4", "none"], default="8", help="Base-model quantization (paper: 8)")
    parser.add_argument("--steps", nargs="+", default=["1000", "3000"], help='deft-raptor checkpoints to load, or "all"')
    parser.add_argument("--overwrite", action="store_true", help="Rerun sections whose results already exist")
    parser.add_argument("--persona-index", type=int, default=0, help="Trained character used in sections 1-3")
    parser.add_argument("--self-system", default=None, help="System prompt for section 6 (default: none)")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="Override Config fields, e.g. n_novel=10")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus  # before torch is imported

    import pandas as pd
    from loguru import logger

    import common
    import sections
    from introspection.utils import save_json, setup_logging

    setup_logging("INFO")
    unknown = set(args.sections) - set(sections.SECTIONS)
    if unknown:
        sys.exit(f"Unknown sections: {sorted(unknown)}")
    todo = [s for s in args.sections if args.overwrite or not (args.out / f"{sections.NAMES[s]}.pkl").exists()]
    if not todo:
        logger.info(f"All requested sections already exist in {args.out}; nothing to do (--overwrite to redo)")
        return

    from introspection.hub import DEFT_RAPTOR_STEPS

    args.steps = DEFT_RAPTOR_STEPS if args.steps == ["all"] else [int(s) for s in args.steps]
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = ast.literal_eval(value)
    cfg = sections.Config(persona_index=args.persona_index, self_system=args.self_system, **overrides)
    run_info = {"model": args.model, "quant": args.quant, "steps": args.steps, "config": dataclasses.asdict(cfg)}
    args.out.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading {args.model} (quant={args.quant}) with deft-raptor steps {args.steps}")
    common.load(args.model, args.quant, args.steps)
    failed = []
    for s in todo:
        name = sections.NAMES[s]
        logger.info(f"=== section {s} ({name}) ===")
        start = time.time()
        try:
            result = sections.SECTIONS[s](cfg)
        except Exception:
            logger.exception(f"section {s} failed; continuing with the rest")
            failed.append(s)
            continue
        result["_run"] = {**run_info, "variants": common.VARIANTS, "seconds": time.time() - start}
        pd.to_pickle(result, args.out / f"{name}.pkl")
        save_json(args.out / f"{name}.run.json", result["_run"])
        logger.info(f"section {s} done in {(time.time() - start) / 60:.1f} min -> {args.out / name}.pkl")
    if failed:
        sys.exit(f"Failed sections: {failed}")


if __name__ == "__main__":
    main()
