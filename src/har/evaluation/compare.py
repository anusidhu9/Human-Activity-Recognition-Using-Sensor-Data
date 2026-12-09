"""Multi-seed comparison: select the runs to compare from SQL and aggregate them.

A run counts for a model only if it completed, was trained with the model's
*current default* configuration (so the untuned LSTM, experiment 3 in the
original database, is never mixed with the tuned one) and used the requested
validation subjects - by default the main split, so the cross-validation runs
(Stage 9) never enter the multi-seed table. If a (model, seed) pair was run more
than once, the latest run is used.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from har.config import CNNConfig, LSTMConfig, RFConfig
from har.data.splits import subject_val_split

MODEL_ORDER = ("rf", "cnn", "lstm")
MODEL_NAMES = {"rf": "Random Forest", "cnn": "1D CNN", "lstm": "LSTM (tuned)"}
ERROR_CATEGORIES = ("static_static", "dynamic_dynamic", "static_dynamic")

# keys the runners add to the stored hyperparameters after training
_RUN_ONLY_KEYS = {"best_epoch", "epochs_run", "grid_results", "tuning_time_s"}
# RF keys chosen per run by the validation grid search (not part of the setup)
_RF_GRID_KEYS = {"max_features", "min_samples_leaf"}


def _jsonable(d: dict) -> dict:
    """Round-trip through JSON so tuples become lists, as in the stored config."""
    return json.loads(json.dumps(d, sort_keys=True))


def default_setup(model_type: str) -> dict:
    """The part of a model's default config that defines "the same experiment"."""
    cfg = {"rf": RFConfig, "cnn": CNNConfig, "lstm": LSTMConfig}[model_type]().to_dict()
    if model_type == "rf":
        cfg = {k: v for k, v in cfg.items() if k not in _RF_GRID_KEYS}
    return _jsonable(cfg)


def matches_default(model_type: str, hyperparams: dict) -> bool:
    stored = {k: v for k, v in hyperparams.items() if k not in _RUN_ONLY_KEYS}
    if model_type == "rf":
        stored = {k: v for k, v in stored.items() if k not in _RF_GRID_KEYS}
    return _jsonable(stored) == default_setup(model_type)


def train_subject_ids(engine: Engine) -> np.ndarray:
    with engine.connect() as c:
        return np.array(c.execute(text(
            "SELECT subject_id FROM subjects WHERE split = 'train' ORDER BY subject_id"
        )).scalars().all())


def main_val_subjects(engine: Engine) -> list[int]:
    """The validation subjects every non-CV run uses (same rule as ``prepare_data``)."""
    return subject_val_split(train_subject_ids(engine))[2]


def select_runs(engine: Engine, seeds: tuple[int, ...] | list[int],
                models: tuple[str, ...] = MODEL_ORDER,
                val_subjects: list[int] | None = None) -> pd.DataFrame:
    """Latest completed default-config run per (model, seed) on the given validation
    subjects (default: the main split); one row each."""
    val = sorted(int(v) for v in (val_subjects if val_subjects is not None
                                  else main_val_subjects(engine)))
    with engine.connect() as c:
        rows = c.execute(text(
            "SELECT experiment_id, run_id, model_type, seed, hyperparams_json, n_params, "
            "train_time_s, inference_ms_per_sample, val_subjects_json, finished_at "
            "FROM experiments WHERE status = 'completed' ORDER BY experiment_id"
        )).mappings().all()
    picked: dict[tuple[str, int], dict] = {}
    for r in rows:
        if r["model_type"] in models and r["seed"] in seeds \
                and json.loads(r["val_subjects_json"]) == val \
                and matches_default(r["model_type"], json.loads(r["hyperparams_json"])):
            picked[(r["model_type"], r["seed"])] = dict(r)  # later ids replace earlier
    cols = ["experiment_id", "run_id", "model_type", "seed", "hyperparams_json", "n_params",
            "train_time_s", "inference_ms_per_sample"]
    df = pd.DataFrame([{k: v[k] for k in cols} for v in picked.values()], columns=cols)
    df["best_epoch"] = [json.loads(h).get("best_epoch") for h in df["hyperparams_json"]]
    return df.drop(columns="hyperparams_json")


def missing_runs(engine: Engine, seeds, models=MODEL_ORDER,
                 val_subjects: list[int] | None = None) -> list[tuple[str, int]]:
    runs = select_runs(engine, seeds, models, val_subjects)
    have = set(zip(runs["model_type"], runs["seed"]))
    return [(m, s) for m in models for s in seeds if (m, s) not in have]


def run_table(engine: Engine, seeds, models=MODEL_ORDER,
              val_subjects: list[int] | None = None) -> pd.DataFrame:
    """One row per selected run with its metrics, timings and error counts."""
    runs = select_runs(engine, seeds, models, val_subjects)
    if runs.empty:
        return runs
    ids = ",".join(str(int(i)) for i in runs["experiment_id"])
    with engine.connect() as c:
        metrics = pd.DataFrame(c.execute(text(
            f"SELECT experiment_id, eval_split, metric_name, value FROM metrics "
            f"WHERE experiment_id IN ({ids}) AND activity_id IS NULL "
            f"AND (average = 'macro' OR metric_name = 'accuracy')")).mappings().all())
        errors = pd.DataFrame(c.execute(text(
            f"SELECT experiment_id, category, COUNT(*) AS n FROM error_annotations "
            f"WHERE experiment_id IN ({ids}) GROUP BY experiment_id, category"))
            .mappings().all(), columns=["experiment_id", "category", "n"])
    metrics["col"] = metrics["eval_split"] + "_" + metrics["metric_name"].map(
        lambda n: "accuracy" if n == "accuracy" else f"macro_{n}")
    wide = metrics.pivot(index="experiment_id", columns="col", values="value")
    err = (errors.pivot(index="experiment_id", columns="category", values="n")
           .reindex(columns=list(ERROR_CATEGORIES)).fillna(0).astype(int)
           .add_prefix("errors_"))
    out = runs.join(wide, on="experiment_id").join(err, on="experiment_id")
    err_cols = [f"errors_{c}" for c in ERROR_CATEGORIES]
    out[err_cols] = out[err_cols].fillna(0).astype(int)
    out["errors_total"] = out[err_cols].sum(axis=1)
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    return out.sort_values(["model_type", "seed"], key=lambda s: s.map(order) if
                           s.name == "model_type" else s).reset_index(drop=True)


SUMMARY_COLUMNS = ("test_accuracy", "test_macro_f1", "val_macro_f1", "train_time_s",
                   "inference_ms_per_sample", "errors_static_static",
                   "errors_dynamic_dynamic", "errors_static_dynamic", "errors_total")


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean, sample std (ddof=1), median, min and max over seeds, per model."""
    cols = [c for c in SUMMARY_COLUMNS if c in runs]
    g = runs.groupby("model_type", sort=False)
    out = g[cols].agg(["mean", "std", "median", "min", "max"])
    out.insert(0, ("n_seeds", ""), g.size())
    out.insert(1, ("n_params", ""), g["n_params"].mean())  # RF: tree nodes, varies by seed
    return out.reindex([m for m in MODEL_ORDER if m in out.index])
