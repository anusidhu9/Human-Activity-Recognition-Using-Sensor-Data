"""Stage 9: subject-grouped cross-validation - train every model on every fold.

Each fold holds out one group of training subjects for validation (early stopping,
RF grid search) and reports on it; the test set is scored once per run as usual.
Resumable: (model, fold) pairs with a completed run are skipped. Then run
scripts/compare_cv.py for the summary.

    python scripts/run_cv.py                     # rf, cnn, lstm x 5 folds, seed 42
    python scripts/run_cv.py --models cnn --folds 0 1
"""

import argparse

from har.config import CV_FOLDS, CV_SEED, PATHS
from har.data.pipeline import prepare_data
from har.db import repository as repo
from har.db.schema import get_engine
from har.evaluation.compare import MODEL_ORDER
from har.evaluation.cv import cv_folds, missing_cv_runs
from har.evaluation.metrics import summary_line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(CV_FOLDS)))
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    if not PATHS.db_path.exists():
        raise SystemExit("Database missing - run scripts/build_db.py first.")
    engine = get_engine(PATHS.db_path)
    dataset_id = repo.latest_dataset_id(engine)
    folds = cv_folds(engine)
    for k, f in enumerate(folds):
        print(f"fold {k}: validation subjects {f}")

    todo = [(m, k) for m, k in missing_cv_runs(engine, tuple(args.models))
            if k in args.folds]
    print(f"{len(todo)} run(s) to train: {todo}")

    for i, (model, k) in enumerate(todo, 1):
        rep = "features" if model == "rf" else "windows"
        data = prepare_data(rep, val_subjects=folds[k])
        print(f"\n=== [{i}/{len(todo)}] {model} fold {k} (val subjects {folds[k]})")
        if model == "rf":
            from har.training.sklearn_runner import run_random_forest
            res = run_random_forest(data, engine, dataset_id, CV_SEED)
        else:
            from har.training.torch_trainer import run_torch_model
            res = run_torch_model(model, data, engine, dataset_id, CV_SEED,
                                  device=args.device, verbose=False)
            print(f"  best epoch {res['fit'].best_epoch} of {res['fit'].epochs_run}")
        print(f"  experiment {res['experiment_id']} | train {res['train_time_s']:.1f}s | "
              f"fold {summary_line(res['val'])}")

    print("\ndone - next: python scripts/compare_cv.py")


if __name__ == "__main__":
    main()
