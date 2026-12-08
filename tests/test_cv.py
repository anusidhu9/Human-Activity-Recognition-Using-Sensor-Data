"""Stage 9 tests: subject k-fold split, fold-aware run selection and CV aggregation."""

import numpy as np
import pytest
from sqlalchemy import text

from har.config import NUM_CLASSES
from har.data.pipeline import prepare_data
from har.data.splits import subject_kfold
from har.db import repository as repo
from har.evaluation import cv
from har.evaluation.compare import main_val_subjects, run_table
from har.viz import plots
from tests.test_compare import add_run, engine  # noqa: F401  (fixture re-export)


# ------------------------------------------------------------------------ splitting
def test_subject_kfold_partitions_subjects():
    subjects = np.repeat(np.arange(1, 22), 3)
    folds = subject_kfold(subjects, 5, seed=42)
    flat = [s for f in folds for s in f]
    assert sorted(flat) == list(range(1, 22))  # every subject exactly once
    assert sorted(len(f) for f in folds) == [4, 4, 4, 4, 5]
    assert folds == subject_kfold(subjects, 5, seed=42)  # deterministic
    assert folds != subject_kfold(subjects, 5, seed=43)
    with pytest.raises(ValueError):
        subject_kfold(subjects, 1)
    with pytest.raises(ValueError):
        subject_kfold(subjects, 22)


def test_prepare_data_with_explicit_val_subjects(synthetic_splits):
    tr, te = synthetic_splits["train"], synthetic_splits["test"]
    d = prepare_data("windows", train=tr, test=te, val_subjects=[5, 1])
    assert d.val_subjects == [1, 5]
    assert set(tr.subjects[d.val_rows]) == {1, 5}
    assert not set(tr.subjects[d.train_rows]) & {1, 5}
    assert len(d.train_rows) + len(d.val_rows) == len(tr.labels)
    with pytest.raises(ValueError):
        prepare_data("features", train=tr, test=te, val_subjects=[2])  # a test subject
    with pytest.raises(ValueError):
        prepare_data("features", train=tr, test=te, val_subjects=sorted(set(tr.subjects)))


# ------------------------------------------------------------------- run selection
def test_cv_runs_stay_out_of_main_split_table(engine):  # noqa: F811
    folds = cv.cv_folds(engine)
    assert main_val_subjects(engine) not in folds
    main = add_run(engine, "rf", 42, 0.90)
    add_run(engine, "rf", 42, 0.99, val_subjects=folds[0])  # later, but a CV run
    assert list(run_table(engine, [42], ("rf",))["experiment_id"]) == [main]
    assert run_table(engine, [42], ("rf",), folds[0])["test_accuracy"].tolist() == [0.99]


def fold_predictions(engine, exp_id, fold, wrong_every=0):  # noqa: F811
    """Validation predictions for one fold's subjects: correct, except every k-th -> class 1."""
    with engine.connect() as c:
        rows = c.execute(text(
            f"SELECT sample_id, activity_id FROM samples WHERE split = 'train' "
            f"AND subject_id IN ({','.join(map(str, fold))}) ORDER BY sample_id")).all()
    ids = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    if wrong_every:
        y[::wrong_every] = 1
    repo.save_predictions(engine, exp_id, "val", ids, np.eye(NUM_CLASSES)[y - 1])
    return len(ids)


def test_cv_tables_oof_and_summary(engine, tmp_path):  # noqa: F811
    folds = cv.cv_folds(engine)
    assert len(cv.missing_cv_runs(engine)) == 3 * len(folds)
    n_windows = 0
    for k, fold in enumerate(folds):
        for model, acc in (("rf", 0.90), ("cnn", 0.92 if k % 2 else 0.88)):
            exp = add_run(engine, model, 42, acc, val_subjects=fold)
            n = fold_predictions(engine, exp, fold, wrong_every=0 if model == "cnn" else 4)
        n_windows += n
    assert cv.missing_cv_runs(engine) == [("lstm", k) for k in range(len(folds))]

    runs = cv.cv_run_table(engine)
    assert list(runs["model_type"]) == ["rf"] * len(folds) + ["cnn"] * len(folds)
    assert list(runs["fold"][: len(folds)]) == list(range(len(folds)))

    oof = cv.pooled_oof(engine, runs).set_index("model_type")
    assert (oof["oof_windows"] == n_windows).all()  # every training window exactly once
    assert oof.loc["cnn", "oof_accuracy"] == pytest.approx(1.0)
    assert oof.loc["rf", "oof_accuracy"] < 1.0

    s = cv.cv_summary(runs, oof.reset_index())
    assert list(s.index) == ["rf", "cnn"]
    assert s.loc["rf", "fold_macro_f1_mean"] == pytest.approx(0.90)
    diff = cv.paired_fold_differences(runs, "cnn", "rf")
    assert len(diff) == len(folds) and diff.round(2).tolist()[:2] == [-0.02, 0.02]
    agree = cv.fold_rank_agreement(runs)
    assert agree["folds"] == len(folds) and agree["same_winner"] == len(folds)
    assert plots.cv_folds(runs, tmp_path / "cv.png").stat().st_size > 1000


def test_pooled_oof_rejects_overlapping_folds(engine):  # noqa: F811
    folds = cv.cv_folds(engine)
    for k in (0, 1):
        exp = add_run(engine, "rf", 42, 0.9, val_subjects=folds[k])
        fold_predictions(engine, exp, folds[0])  # both runs predict fold 0's windows
    with pytest.raises(RuntimeError):
        cv.pooled_oof(engine, cv.cv_run_table(engine))
