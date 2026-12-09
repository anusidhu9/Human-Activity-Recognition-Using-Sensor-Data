"""Stage 12: nested subject cross-validation for rf, cnn and lstm.

For every outer fold, each model's search space is evaluated on an inner split of
the remaining subjects, the winner is refit on all of them, and only then scored
on the outer fold (and the test set). Resumable: progress is saved in
artifacts/results/nested_cv.json after every training run. Then run
scripts/compare_nested_cv.py.

    python scripts/run_nested_cv.py                  # rf, cnn, lstm x 5 outer folds
    python scripts/run_nested_cv.py --models rf --folds 0 1
"""

import argparse

from har.config import CV_FOLDS, CV_SEED, PATHS
from har.db.schema import get_engine
from har.evaluation.compare import MODEL_ORDER
from har.evaluation.cv import cv_folds
from har.evaluation.nested_cv import NestedState, inner_val_fold, run_outer_fold
from har.utils import get_device

STATE_PATH = PATHS.root / "artifacts" / "results" / "nested_cv.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(CV_FOLDS)))
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    if not PATHS.db_path.exists():
        raise SystemExit("Database missing - run scripts/build_db.py first.")
    folds = cv_folds(get_engine(PATHS.db_path))
    state = NestedState(STATE_PATH, folds, CV_SEED)
    device = get_device(args.device)
    for k in args.folds:
        print(f"outer fold {k}: score on {folds[k]}, "
              f"inner validation {folds[inner_val_fold(k, len(folds))]}")

    for model in args.models:  # rf first: fast, so partial results come early
        for k in args.folds:
            print(f"\n=== {model} outer fold {k}", flush=True)
            run_outer_fold(model, k, state, CV_SEED, device,
                           log=lambda s: print(s, flush=True))
    print("\ndone - next: python scripts/compare_nested_cv.py")


if __name__ == "__main__":
    main()
