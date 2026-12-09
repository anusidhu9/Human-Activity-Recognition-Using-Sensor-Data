"""Stage 12 tests: holdout subjects in the pipeline, LR replay, nested CV bookkeeping."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from har.config import CNNConfig
from har.data.pipeline import prepare_data
from har.data.splits import subject_kfold
from har.evaluation import nested_cv
from har.evaluation.nested_cv import (
    NestedState, inner_val_fold, nested_fold_table, nested_pooled, rf_candidates, run_outer_fold,
)
from har.training.torch_trainer import lr_schedule_from_history

CPU = torch.device("cpu")


def test_prepare_data_holdout_subjects(synthetic_splits):
    tr, te = synthetic_splits["train"], synthetic_splits["test"]
    d = prepare_data("windows", train=tr, test=te, val_subjects=[3], holdout_subjects=[5, 1])
    assert d.holdout_subjects == [1, 5]
    assert set(tr.subjects[d.holdout_rows]) == {1, 5}
    assert set(tr.subjects[d.train_rows]) == {6, 7, 8}
    assert len(d.train_rows) + len(d.val_rows) + len(d.holdout_rows) == len(tr.labels)
    np.testing.assert_allclose(d.X_holdout, d.standardizer.transform(tr.windows[d.holdout_rows]))
    # no validation rows at all (nested CV final refit)
    f = prepare_data("features", train=tr, test=te, val_subjects=[], holdout_subjects=[1])
    assert len(f.X_val) == 0 and set(tr.subjects[f.train_rows]) == {3, 5, 6, 7, 8}
    with pytest.raises(ValueError):
        prepare_data("features", train=tr, test=te, val_subjects=[1], holdout_subjects=[1])
    with pytest.raises(ValueError):
        prepare_data("features", train=tr, test=te, holdout_subjects=[1])  # val not given
    with pytest.raises(ValueError):
        prepare_data("features", train=tr, test=te, val_subjects=[3], holdout_subjects=[2])


def test_lr_schedule_from_history():
    hist = [{"lr": 1e-3}, {"lr": 1e-3}, {"lr": 5e-4}, {"lr": 5e-4}]
    assert lr_schedule_from_history(hist, 1, 1e-3) == [1e-3]
    assert lr_schedule_from_history(hist, 4, 1e-3) == [1e-3, 1e-3, 1e-3, 5e-4]
    with pytest.raises(ValueError):
        lr_schedule_from_history(hist, 5, 1e-3)


def test_inner_val_fold_and_rf_grid():
    assert [inner_val_fold(k, 5) for k in range(5)] == [1, 2, 3, 4, 0]
    assert len(rf_candidates()) == 4


def _folds(synthetic_splits):
    return subject_kfold(synthetic_splits["train"].subjects, 3, seed=0)


def test_nested_rf_no_leakage_and_full_coverage(synthetic_splits, tmp_path, monkeypatch):
    tr, te = synthetic_splits["train"], synthetic_splits["test"]
    folds = _folds(synthetic_splits)
    seen = []  # every training set the RF is fitted on
    real_build = nested_cv.build_random_forest

    def spy_build(*a, **kw):
        est = real_build(*a, **kw)
        orig_fit = est.fit
        est.fit = lambda X, y: (seen.append(X.copy()), orig_fit(X, y))[1]
        return est
    monkeypatch.setattr(nested_cv, "build_random_forest", spy_build)

    state = NestedState(tmp_path / "n.json", folds, 0)
    for k in range(len(folds)):
        rec = run_outer_fold("rf", k, state, 0, train=tr, test=te, log=lambda s: None)
        outer_rows = np.flatnonzero(np.isin(tr.subjects, folds[k]))
        assert rec["outer_rows"] == outer_rows.tolist()
        assert rec["selected"] in rf_candidates()
        assert rec["n_train_windows"] == len(tr.labels) - len(outer_rows)
    # no fitted training set ever contains a window of its outer fold (features are unique rows)
    outer_feats = {k: tr.features[np.isin(tr.subjects, folds[k])] for k in range(len(folds))}
    per_fold = (len(rf_candidates()) + 1)
    for i, X in enumerate(seen):
        k = i // per_fold
        assert not (X[:, None, :] == outer_feats[k][None, :, :]).all(-1).any()

    pooled = nested_pooled(state.data).set_index("model_type")
    assert pooled.loc["rf", "oof_windows"] == len(tr.labels)  # every window exactly once
    table = nested_fold_table(state.data)
    assert list(table["fold"]) == list(range(len(folds)))


def test_nested_torch_resumes_and_replays(synthetic_splits, tmp_path, monkeypatch):
    tr, te = synthetic_splits["train"], synthetic_splits["test"]
    folds = _folds(synthetic_splits)
    small = replace(CNNConfig(channels=(4, 4, 4)),
                    train=replace(CNNConfig().train, max_epochs=3, patience=2, batch_size=16))
    cands = {"baseline": small, "kernel3": replace(small, kernel_size=3)}
    monkeypatch.setattr(nested_cv, "torch_candidates", lambda m: cands)
    path = tmp_path / "n.json"

    rec = run_outer_fold("cnn", 0, NestedState(path, folds, 0), 0, CPU, train=tr, test=te,
                         log=lambda s: None)
    inner = NestedState(path, folds, 0).inner("cnn", 0)
    assert set(inner) == set(cands)
    best = max(cands, key=lambda n: inner[n]["val_macro_f1"])
    assert rec["selected"] == best
    assert rec["epochs"] == inner[best]["best_epoch"] == len(inner[best]["lr_schedule"])

    calls = []  # a second call must reuse everything (resume) and train nothing
    monkeypatch.setattr(nested_cv, "fit", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(nested_cv, "fit_fixed", lambda *a, **k: calls.append(1))
    again = run_outer_fold("cnn", 0, NestedState(path, folds, 0), 0, CPU, train=tr, test=te,
                           log=lambda s: None)
    assert calls == [] and again == rec
    with pytest.raises(SystemExit):  # same file, other folds
        NestedState(path, folds[::-1], 0)
