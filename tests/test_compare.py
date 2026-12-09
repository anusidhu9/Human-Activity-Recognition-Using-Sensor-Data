"""Stage 7 tests: run selection and multi-seed aggregation."""

import json

import numpy as np
import pytest

from har.config import LSTMConfig, RFConfig
from har.db import repository as repo
from har.db.ingest import ingest_metadata
from har.db.schema import create_schema, get_engine
from har.evaluation.compare import (
    default_setup, main_val_subjects, matches_default, missing_runs, run_table, select_runs,
    summarize,
)
from tests.test_db import MANIFEST


@pytest.fixture
def engine(tmp_path, synthetic_splits, synthetic_dataset_dir):
    eng = get_engine(tmp_path / "cmp.sqlite")
    create_schema(eng)
    ingest_metadata(eng, synthetic_splits, MANIFEST, dataset_dir=synthetic_dataset_dir)
    return eng


def add_run(engine, model, seed, acc, hyperparams=None, status="completed", n_errors=0,
            val_subjects=None):
    did = repo.latest_dataset_id(engine)
    val = val_subjects if val_subjects is not None else main_val_subjects(engine)
    hp = hyperparams if hyperparams is not None else default_setup(model)
    exp = repo.create_experiment(engine, run_id=f"{model}_{seed}_{acc}_{status}_{val}",
                                 dataset_id=did, model_type=model,
                                 input_representation="x", hyperparams=hp, seed=seed,
                                 device="cpu", val_subjects=val)
    rows = [{"metric_name": "accuracy", "value": acc}] + [
        {"metric_name": k, "average": "macro", "value": acc} for k in ("precision", "recall", "f1")]
    repo.save_metrics(engine, exp, "test", rows)
    repo.save_metrics(engine, exp, "val", rows)
    ids = repo.sample_ids(engine, did, "test")[:n_errors]
    repo.save_error_annotations(engine, exp, [{"sample_id": int(s), "category": "static_static"}
                                              for s in ids])
    repo.finish_experiment(engine, exp, status=status, n_params=100, train_time_s=10.0,
                           inference_ms_per_sample=0.5,
                           hyperparams_json=json.dumps({**hp, "best_epoch": 3}))
    return exp


def test_matches_default_ignores_run_only_and_grid_keys():
    rf = {**RFConfig().to_dict(), "max_features": 0.2, "min_samples_leaf": 5,
          "grid_results": [], "tuning_time_s": 1.0}
    assert matches_default("rf", rf)
    assert not matches_default("rf", {**rf, "n_estimators": 10})
    lstm = {**LSTMConfig().to_dict(), "best_epoch": 14, "epochs_run": 24}
    assert matches_default("lstm", json.loads(json.dumps(lstm)))
    untuned = LSTMConfig(dropout=0.3, bidirectional=False, pool="last").to_dict()
    assert not matches_default("lstm", untuned)


def test_select_runs_latest_default_completed_only(engine):
    untuned = LSTMConfig(dropout=0.3, bidirectional=False, pool="last").to_dict()
    add_run(engine, "lstm", 42, 0.86, hyperparams=untuned)  # other config: ignored
    first = add_run(engine, "lstm", 42, 0.80)
    latest = add_run(engine, "lstm", 42, 0.89)  # rerun replaces the earlier one
    add_run(engine, "lstm", 43, 0.99, status="failed")  # failed: ignored
    add_run(engine, "lstm", 99, 0.90)  # seed not requested
    runs = select_runs(engine, [42, 43], models=("lstm",))
    assert list(runs["experiment_id"]) == [latest] and first != latest
    assert missing_runs(engine, [42, 43], models=("lstm",)) == [("lstm", 43)]


def test_run_table_and_summary(engine):
    for seed, acc, errs in [(42, 0.90, 3), (43, 0.92, 1), (44, 0.94, 2)]:
        add_run(engine, "rf", seed, acc, n_errors=errs)
    add_run(engine, "cnn", 42, 0.93)
    runs = run_table(engine, [42, 43, 44])
    assert list(runs["model_type"]) == ["rf", "rf", "rf", "cnn"]
    assert list(runs["errors_static_static"][:3]) == [3, 1, 2]
    assert (runs["errors_static_dynamic"] == 0).all()
    s = summarize(runs)
    assert list(s.index) == ["rf", "cnn"]
    assert s.loc["rf", ("n_seeds", "")] == 3
    assert s.loc["rf", ("test_accuracy", "mean")] == pytest.approx(0.92)
    assert s.loc["rf", ("test_accuracy", "std")] == pytest.approx(np.std([.90, .92, .94], ddof=1))
    assert s.loc["rf", ("errors_total", "mean")] == pytest.approx(2.0)
    assert s.loc["rf", ("test_accuracy", "median")] == pytest.approx(0.92)
    assert np.isnan(s.loc["cnn", ("test_accuracy", "std")])  # one seed: std undefined
