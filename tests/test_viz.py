"""Stage 8 tests: figure data queries and that every figure renders."""

import json

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from har.config import NUM_CLASSES
from har.db import repository as repo
from har.evaluation.compare import run_table
from har.viz import data, plots
from tests.test_compare import add_run, engine  # noqa: F401  (fixture re-export)


def predict(engine, exp_id, wrong_every=0):  # noqa: F811
    """Store test predictions equal to the truth, except every k-th sample predicted as class 1."""
    did = repo.latest_dataset_id(engine)
    ids = repo.sample_ids(engine, did, "test")
    with engine.connect() as c:
        truth = dict(c.execute(text("SELECT sample_id, activity_id FROM samples")).all())
    y = np.array([truth[int(i)] for i in ids])
    if wrong_every:
        y[::wrong_every] = 1
    probs = np.eye(NUM_CLASSES)[y - 1]
    repo.save_predictions(engine, exp_id, "test", ids, probs)
    return ids, np.array([truth[int(i)] for i in ids]), y


def test_confusion_counts_sum_over_runs(engine):  # noqa: F811
    a, b = add_run(engine, "cnn", 42, 0.9), add_run(engine, "cnn", 43, 0.9)
    ids, true, _ = predict(engine, a)
    predict(engine, b, wrong_every=2)
    cm = data.confusion_counts(engine, [a, b])
    assert cm.shape == (NUM_CLASSES, NUM_CLASSES)
    assert cm.sum() == 2 * len(ids)
    # run a is perfect, so the true-class totals are exactly twice the class counts
    assert (cm.sum(axis=1) == 2 * np.bincount(true - 1, minlength=NUM_CLASSES)).all()
    assert np.trace(data.confusion_counts(engine, [a])) == len(ids)
    with pytest.raises(ValueError):
        data.confusion_counts(engine, [])


def test_per_class_and_per_subject(engine):  # noqa: F811
    exp = add_run(engine, "rf", 42, 0.9)
    repo.save_metrics(engine, exp, "test", [
        {"metric_name": "f1", "activity_id": k, "value": k / 10} for k in range(1, 7)])
    f1 = data.per_class_metric(engine, [exp], "f1")
    assert len(f1) == 6 and f1.set_index("activity_id")["value"][6] == pytest.approx(0.6)
    assert f1.set_index("activity_id")["activity"][6] == "LAYING"

    predict(engine, exp)
    subj = data.per_subject_accuracy(engine, [exp])
    assert (subj["accuracy"] == 1.0).all() and subj["n"].sum() > 0


def test_training_histories_reads_checkpoint(engine, tmp_path):  # noqa: F811
    exp = add_run(engine, "cnn", 42, 0.9)
    rf = add_run(engine, "rf", 42, 0.9)  # no history file: skipped
    ckpt = tmp_path / "ck" / "cnn_s42"
    ckpt.mkdir(parents=True)
    (ckpt / "history.json").write_text(json.dumps({"history": [
        {"epoch": e, "train_loss": 1 / e, "val_loss": 1 / e, "val_macro_f1": e / 10,
         "val_acc": e / 10, "lr": 1e-3} for e in (1, 2, 3)]}))
    repo.finish_experiment(engine, exp, checkpoint_path="ck/cnn_s42")
    h = data.training_histories(engine, [exp, rf], tmp_path)
    assert list(h["epoch"]) == [1, 2, 3] and set(h["model_type"]) == {"cnn"}


def test_all_figures_render(engine, tmp_path):  # noqa: F811
    for model in ("rf", "cnn", "lstm"):
        for seed in (42, 43):
            exp = add_run(engine, model, seed, 0.9)
            predict(engine, exp, wrong_every=3)
            repo.save_metrics(engine, exp, "test", [
                {"metric_name": "f1", "activity_id": k, "value": 0.9} for k in range(1, 7)])
    runs = run_table(engine, [42, 43])
    ids = runs["experiment_id"].tolist()
    model_of = dict(zip(runs["experiment_id"], runs["model_type"]))
    f1 = data.per_class_metric(engine, ids).assign(model_type=lambda d: d["experiment_id"].map(model_of))
    subj = data.per_subject_accuracy(engine, ids).assign(
        model_type=lambda d: d["experiment_id"].map(model_of))
    cms = {m: data.confusion_counts(engine, runs.loc[runs["model_type"] == m, "experiment_id"])
           for m in ("rf", "cnn", "lstm")}
    hist = pd.DataFrame([{"model_type": m, "seed": s, "epoch": e, "val_macro_f1": 0.8 + e / 100}
                         for m in ("cnn", "lstm") for s in (42, 43) for e in range(1, 6)])
    out = [
        plots.model_comparison(runs, tmp_path / "a.png"),
        plots.confusion_matrices(cms, tmp_path / "b.png"),
        plots.per_class_f1(f1, tmp_path / "c.png"),
        plots.training_curves(hist, tmp_path / "d.png"),
        plots.per_subject_accuracy(subj, tmp_path / "e.png"),
    ]
    assert all(p.exists() and p.stat().st_size > 1000 for p in out)


def test_seed_label():
    assert plots._seed_label([44, 42, 43]) == "seeds 42-44"
    assert plots._seed_label([42, 44]) == "seeds 42, 44"
    assert plots._seed_label([42, 42]) == "seed 42"
