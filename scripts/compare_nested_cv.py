"""Stage 12: summarise nested cross-validation and compare it with plain CV (Stage 9).

Reads artifacts/results/nested_cv.json (and the Stage 9 runs from SQL), writes
artifacts/results/nested_cv_folds.csv and nested_cv_summary.csv, prints tables.

    python scripts/compare_nested_cv.py
"""

import json

import pandas as pd

from har.config import PATHS
from har.db.schema import get_engine
from har.evaluation.compare import MODEL_NAMES, MODEL_ORDER
from har.evaluation.cv import cv_run_table, pooled_oof
from har.evaluation.nested_cv import nested_fold_table, nested_pooled

STATE_PATH = PATHS.root / "artifacts" / "results" / "nested_cv.json"


def main() -> None:
    if not STATE_PATH.exists():
        raise SystemExit("no nested CV results yet - run scripts/run_nested_cv.py")
    state = json.loads(STATE_PATH.read_text())
    folds = nested_fold_table(state)
    if folds.empty:
        raise SystemExit("no finished outer folds yet")
    pooled = nested_pooled(state).set_index("model_type")

    engine = get_engine(PATHS.db_path)
    plain_runs = cv_run_table(engine)
    plain = pooled_oof(engine, plain_runs).set_index("model_type")
    plain_fold = plain_runs.set_index(["model_type", "fold"])["val_macro_f1"]
    plain_test = plain_runs.groupby("model_type")["test_macro_f1"].mean()

    folds["plain_cv_macro_f1"] = [plain_fold.get((m, k)) for m, k in
                                  zip(folds["model_type"], folds["fold"])]
    rows = []
    for m in [m for m in MODEL_ORDER if m in pooled.index]:
        f = folds[folds["model_type"] == m]
        rows.append({
            "model_type": m, "outer_folds": len(f),
            "nested_fold_macro_f1_mean": f["outer_macro_f1"].mean(),
            "nested_fold_macro_f1_std": f["outer_macro_f1"].std(),
            "nested_oof_macro_f1": pooled.loc[m, "oof_macro_f1"],
            "plain_cv_oof_macro_f1": plain.loc[m, "oof_macro_f1"] if m in plain.index else None,
            "nested_test_macro_f1_mean": f["test_macro_f1"].mean(),
            "nested_test_macro_f1_std": f["test_macro_f1"].std(),
            "plain_cv_test_macro_f1_mean": plain_test.get(m),
            "selected": ", ".join(f"{k}:{s}" for k, s in zip(f["fold"], f["selected"])),
        })
    summary = pd.DataFrame(rows).set_index("model_type")

    out_dir = PATHS.root / "artifacts" / "results"
    folds.to_csv(out_dir / "nested_cv_folds.csv", index=False, float_format="%.6f")
    summary.to_csv(out_dir / "nested_cv_summary.csv", float_format="%.6f")

    print("\nper outer fold:")
    print(folds.to_string(index=False))
    print("\n| Model | Outer folds | Nested: fold macro F1 | Nested: pooled out-of-fold | "
          "Plain CV (Stage 9): pooled out-of-fold | Nested: test macro F1 | "
          "Plain CV: test macro F1 |")
    print("|---|---|---|---|---|---|---|")
    for m, s in summary.iterrows():
        print(f"| {MODEL_NAMES[m]} | {s['outer_folds']} "
              f"| {s['nested_fold_macro_f1_mean']:.4f} ± {s['nested_fold_macro_f1_std']:.4f} "
              f"| {s['nested_oof_macro_f1']:.4f} | {s['plain_cv_oof_macro_f1']:.4f} "
              f"| {s['nested_test_macro_f1_mean']:.4f} ± {s['nested_test_macro_f1_std']:.4f} "
              f"| {s['plain_cv_test_macro_f1_mean']:.4f} |")
    print("\nselected per outer fold:")
    for m, s in summary.iterrows():
        print(f"  {MODEL_NAMES[m]}: {s['selected']}")
    print(f"\nwrote {out_dir / 'nested_cv_folds.csv'} and {out_dir / 'nested_cv_summary.csv'}")


if __name__ == "__main__":
    main()
