"""Stage 8: draw the report figures from the multi-seed runs into artifacts/figures/.

Uses the same run selection as scripts/compare_models.py (latest completed
default-config run per model and seed).

    python scripts/make_figures.py
"""

from har.config import PATHS, SEEDS
from har.db.schema import get_engine
from har.evaluation.compare import MODEL_ORDER, missing_runs, run_table
from har.viz import data, plots


def main() -> None:
    if not PATHS.db_path.exists():
        raise SystemExit("Database missing - run scripts/build_db.py first.")
    engine = get_engine(PATHS.db_path)
    missing = missing_runs(engine, SEEDS)
    if missing:
        raise SystemExit(f"runs missing: {missing} - run scripts/run_seeds.py first")

    runs = run_table(engine, SEEDS)
    ids = runs["experiment_id"].tolist()
    model_of = dict(zip(runs["experiment_id"], runs["model_type"]))
    out = PATHS.figures_dir

    cms = {m: data.confusion_counts(engine, runs.loc[runs["model_type"] == m, "experiment_id"])
           for m in MODEL_ORDER}
    f1 = data.per_class_metric(engine, ids, "f1")
    f1["model_type"] = f1["experiment_id"].map(model_of)
    subj = data.per_subject_accuracy(engine, ids)
    subj["model_type"] = subj["experiment_id"].map(model_of)
    hist = data.training_histories(engine, ids, PATHS.root)

    written = [
        plots.model_comparison(
            runs, out / "model_comparison.png",
            title="Validation favours the Random Forest; test favours the CNN by a small margin"),
        plots.confusion_matrices(cms, out / "confusion_matrices.png", n_runs=len(SEEDS)),
        plots.per_class_f1(f1, out / "per_class_f1.png"),
        plots.training_curves(hist, out / "training_curves.png"),
        plots.per_subject_accuracy(subj, out / "per_subject_accuracy.png"),
    ]
    for p in written:
        print("wrote", p.relative_to(PATHS.root))


if __name__ == "__main__":
    main()
