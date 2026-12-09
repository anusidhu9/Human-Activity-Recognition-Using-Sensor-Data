"""Stage 7: aggregate the multi-seed runs stored in SQL (mean +- std over seeds).

Writes artifacts/results/multiseed_runs.csv (one row per run) and
artifacts/results/multiseed_summary.csv (one row per model), and prints a
markdown table. Read-only on the database; safe to re-run.

    python scripts/compare_models.py
"""

import argparse

from har.config import PATHS, SEEDS
from har.db.schema import get_engine
from har.evaluation.compare import MODEL_NAMES, MODEL_ORDER, run_table, summarize


def pm(s, col, digits):
    return f"{s[(col, 'mean')]:.{digits}f} ± {s[(col, 'std')]:.{digits}f}"


def med(s, col, digits):
    """Median [min-max]: timings are skewed by machine load and sleep, so no mean ± std."""
    return (f"{s[(col, 'median')]:.{digits}f} [{s[(col, 'min')]:.{digits}f}-"
            f"{s[(col, 'max')]:.{digits}f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()

    engine = get_engine(PATHS.db_path)
    runs = run_table(engine, args.seeds)
    missing = [(m, s) for m in MODEL_ORDER for s in args.seeds
               if not ((runs["model_type"] == m) & (runs["seed"] == s)).any()] \
        if not runs.empty else [(m, s) for m in MODEL_ORDER for s in args.seeds]
    if missing:
        print(f"warning: no run yet for {missing} - run scripts/run_seeds.py")
    if runs.empty:
        raise SystemExit("nothing to compare")

    out_dir = PATHS.root / "artifacts" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "multiseed_runs.csv", index=False, float_format="%.6f")
    summary = summarize(runs)
    flat = summary.copy()
    flat.columns = [f"{a}_{b}" if b else a for a, b in flat.columns]
    flat.to_csv(out_dir / "multiseed_summary.csv", float_format="%.6f")

    print("\nper run (test set):")
    print(runs[["model_type", "seed", "experiment_id", "best_epoch", "test_accuracy",
                "test_macro_f1", "val_macro_f1", "train_time_s", "inference_ms_per_sample",
                "errors_total"]].to_string(index=False))

    print("\n| Model | Seeds | Test accuracy | Macro F1 | Val macro F1 | Train time (s), median [range] "
          "| Inference (ms/window), median [range] | Errors: static / dynamic / cross |")
    print("|---|---|---|---|---|---|---|---|")
    for m, s in summary.iterrows():
        errs = " / ".join(f"{s[(c, 'mean')]:.0f}" for c in
                          ("errors_static_static", "errors_dynamic_dynamic",
                           "errors_static_dynamic"))
        print(f"| {MODEL_NAMES[m]} | {int(s[('n_seeds', '')])} | {pm(s, 'test_accuracy', 4)} "
              f"| {pm(s, 'test_macro_f1', 4)} | {pm(s, 'val_macro_f1', 4)} "
              f"| {med(s, 'train_time_s', 0)} | {med(s, 'inference_ms_per_sample', 3)} | {errs} |")
    print(f"\nwrote {out_dir / 'multiseed_runs.csv'} and {out_dir / 'multiseed_summary.csv'}")


if __name__ == "__main__":
    main()
