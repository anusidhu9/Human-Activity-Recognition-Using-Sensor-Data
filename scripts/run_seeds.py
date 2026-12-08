"""Stage 7: train every model on every seed (default configs), recording each run in SQL.

Resumable: a (model, seed) pair that already has a completed run with the
current default configuration is skipped, so the script can be stopped and
restarted. Then run scripts/compare_models.py for the summary.

    python scripts/run_seeds.py                       # rf, cnn, lstm x seeds 42 43 44
    python scripts/run_seeds.py --models rf cnn --seeds 42 43
"""

import argparse

from har.config import PATHS, SEEDS
from har.data.pipeline import prepare_data
from har.db import repository as repo
from har.db.schema import get_engine
from har.evaluation.compare import MODEL_ORDER, missing_runs
from har.evaluation.metrics import summary_line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    if not PATHS.db_path.exists():
        raise SystemExit("Database missing - run scripts/build_db.py first.")
    engine = get_engine(PATHS.db_path)
    dataset_id = repo.latest_dataset_id(engine)

    todo = missing_runs(engine, args.seeds, tuple(args.models))
    done = len(args.models) * len(args.seeds) - len(todo)
    print(f"{done} run(s) already in the database; {len(todo)} to train: {todo}")

    data = {}
    for i, (model, seed) in enumerate(todo, 1):
        rep = "features" if model == "rf" else "windows"
        if rep not in data:
            data[rep] = prepare_data(rep)
        print(f"\n=== [{i}/{len(todo)}] {model} seed {seed}")
        if model == "rf":
            from har.training.sklearn_runner import run_random_forest
            res = run_random_forest(data[rep], engine, dataset_id, seed)
        else:
            from har.training.torch_trainer import run_torch_model
            res = run_torch_model(model, data[rep], engine, dataset_id, seed,
                                  device=args.device, verbose=False)
            print(f"  best epoch {res['fit'].best_epoch} of {res['fit'].epochs_run}")
        print(f"  experiment {res['experiment_id']} | train {res['train_time_s']:.1f}s | "
              f"test {summary_line(res['test'])}")

    print("\nall runs present - next: python scripts/compare_models.py")


if __name__ == "__main__":
    main()
