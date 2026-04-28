from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .evaluator import Evaluator
from .report import print_report, save_csv, save_json


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eval_lyrics",
        description="Evaluate time-synced lyrics transcription quality.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  #Примера 
  python -m eval_lyrics --ref ground_truth/ --pred predictions/

  # French 
  python -m eval_lyrics --ref ground_truth/ --pred predictions/ --lang fr

  python -m eval_lyrics --ref gt/ --pred preds/ --out out/track_results.csv
""",
    )
    p.add_argument(
        "--ref", required=True, type=Path,
        help="Folder containing ground-truth .json or .lrc files",
    )
    p.add_argument(
        "--pred", required=True, type=Path,
        help="Folder containing prediction .json files (matched by stem)",
    )
    p.add_argument(
        "--lang", default="all",
        help="ISO 639-1 language code to filter, or 'all' (default: all)",
    )
    p.add_argument(
        "--out", default="results.csv", type=Path,
        help="Output CSV path for per-track results (default: results.csv)",
    )
    p.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)-8s %(message)s",
    )

    if not args.ref.is_dir():
        logging.error("--ref must be a directory: %s", args.ref)
        return 1
    if not args.pred.is_dir():
        logging.error("--pred must be a directory: %s", args.pred)
        return 1

    lang_filter = None if args.lang == "all" else args.lang

    evaluator = Evaluator()
    results = evaluator.evaluate_folder(args.ref, args.pred, lang_filter=lang_filter)

    if not results:
        logging.error("No tracks evaluated. Check --ref / --pred paths and file naming.")
        return 1

    agg = evaluator.aggregate(results)
    print_report(agg)


    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_csv(results, args.out)
    logging.info("Per-track results → %s", args.out)

    agg_path = args.out.with_suffix(".agg.json")
    save_json(agg, agg_path)
    logging.info("Aggregate stats  → %s", agg_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
