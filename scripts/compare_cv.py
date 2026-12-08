"""Stage 9: summarise the subject-grouped cross-validation runs stored in SQL.

Writes artifacts/results/cv_runs.csv (one row per model and fold),
artifacts/results/cv_summary.csv (one row per model) and
artifacts/figures/cv_folds.png, and prints markdown tables. Read-only on the
database; safe to re-run.

    python scripts/compare_cv.py
"""

from itertools import combinations

from har.config import PATHS
from har.db.schema import get_engine
from har.evaluation import cv
from har.evaluation.compare import MODEL_NAMES
from har.viz import plots


def main() -> None:
    engine = get_engine(PATHS.db_path)
    missing = cv.missing_cv_runs(engine)
    if missing:
        print(f"warning: no run yet for {missing} - run scripts/run_cv.py")
    runs = cv.cv_run_table(engine)
    if runs.empty:
        raise SystemExit("nothing to compare")

    oof = cv.pooled_oof(engine, runs)
    summary = cv.cv_summary(runs, oof)
    out_dir = PATHS.root / "artifacts" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "cv_runs.csv", index=False, float_format="%.6f")
    summary.to_csv(out_dir / "cv_summary.csv", float_format="%.6f")
    fig = plots.cv_folds(runs, PATHS.figures_dir / "cv_folds.png")

    print("\nper fold:")
    print(runs[["model_type", "fold", "val_subjects", "experiment_id", "best_epoch",
                "val_macro_f1", "test_macro_f1", "train_time_s"]].to_string(index=False))

    print("\n| Model | Folds | Fold macro F1 (held-out subjects) | Pooled out-of-fold macro F1 "
          "| Test macro F1 (5 fold models) |")
    print("|---|---|---|---|---|")
    for m, s in summary.iterrows():
        print(f"| {MODEL_NAMES[m]} | {int(s['n_folds'])} "
              f"| {s['fold_macro_f1_mean']:.4f} ± {s['fold_macro_f1_std']:.4f} "
              f"| {s['oof_macro_f1']:.4f} "
              f"| {s['test_macro_f1_mean']:.4f} ± {s['test_macro_f1_std']:.4f} |")

    print("\npaired, same held-out subjects (fold macro F1 difference per fold):")
    models = list(summary.index)
    for a, b in combinations(models, 2):
        d = cv.paired_fold_differences(runs, a, b)
        print(f"  {MODEL_NAMES[a]} - {MODEL_NAMES[b]}: mean {d.mean():+.4f}, "
              f"{a} better on {(d > 0).sum()}/{len(d)} folds  {[round(x, 4) for x in d]}")
    agree = cv.fold_rank_agreement(runs)
    print(f"\nfold winner = test winner on {agree['same_winner']}/{agree['folds']} folds "
          f"(fold: {agree['fold_winners']}, test: {agree['test_winners']})")
    print(f"\nwrote {out_dir / 'cv_runs.csv'}, {out_dir / 'cv_summary.csv'}, "
          f"{fig.relative_to(PATHS.root)}")


if __name__ == "__main__":
    main()
