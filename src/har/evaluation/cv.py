"""Stage 9: subject-grouped cross-validation over the official training subjects.

The 21 training subjects are split into ``CV_FOLDS`` groups. For fold k every
model is trained on the other groups, uses group k for early stopping / grid
search, and is evaluated on group k (its out-of-fold score) and, once, on the
official test set. A fold's runs are found in SQL by their validation subjects,
so they never mix with the main-split runs of the multi-seed comparison.

Three CV views per model:
* fold scores      - macro F1 on each fold's held-out subjects (mean ± std over folds)
* pooled OOF       - every training window predicted once, by the model that did not
                     see its subject; one macro F1 over all 7,352 windows
* test             - the 5 fold models scored on the test set (mean ± std)
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sqlalchemy import text
from sqlalchemy.engine import Engine

from har.config import CV_FOLDS, CV_SEED
from har.data.splits import subject_kfold
from har.evaluation.compare import (
    MODEL_ORDER, main_val_subjects, run_table, select_runs, train_subject_ids,
)


def cv_folds(engine: Engine, n_folds: int = CV_FOLDS) -> list[list[int]]:
    folds = subject_kfold(train_subject_ids(engine), n_folds)
    if main_val_subjects(engine) in folds:  # would make CV and main-split runs indistinguishable
        raise RuntimeError("a CV fold equals the main validation split")
    return folds


def missing_cv_runs(engine: Engine, models=MODEL_ORDER, seed: int = CV_SEED,
                    n_folds: int = CV_FOLDS) -> list[tuple[str, int]]:
    """(model, fold index) pairs without a completed run."""
    todo = []
    for k, fold in enumerate(cv_folds(engine, n_folds)):
        have = set(select_runs(engine, [seed], models, fold)["model_type"])
        todo += [(m, k) for m in models if m not in have]
    return sorted(todo, key=lambda t: (MODEL_ORDER.index(t[0]), t[1]))


def cv_run_table(engine: Engine, models=MODEL_ORDER, seed: int = CV_SEED,
                 n_folds: int = CV_FOLDS) -> pd.DataFrame:
    """One row per (model, fold) run with its fold (val) and test metrics."""
    frames = []
    for k, fold in enumerate(cv_folds(engine, n_folds)):
        t = run_table(engine, [seed], models, fold)
        if not t.empty:
            t.insert(2, "fold", k)
            t.insert(3, "val_subjects", ",".join(map(str, fold)))
            frames.append(t)
    if not frames:
        return pd.DataFrame()
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["model_type", "fold"], key=lambda s: s.map(order)
                           if s.name == "model_type" else s).reset_index(drop=True)


def pooled_oof(engine: Engine, runs: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold accuracy and macro F1 per model, over all held-out windows pooled."""
    rows = []
    for m, g in runs.groupby("model_type", sort=False):
        ids = ",".join(str(int(i)) for i in g["experiment_id"])
        with engine.connect() as c:
            p = pd.DataFrame(c.execute(text(
                f"SELECT sample_id, true_activity_id, pred_activity_id "
                f"FROM v_predictions_with_truth WHERE eval_split = 'val' "
                f"AND experiment_id IN ({ids})")).all(),
                columns=["sample_id", "y", "pred"])
        if p["sample_id"].duplicated().any():
            raise RuntimeError(f"{m}: a training window was held out in more than one fold")
        rows.append({"model_type": m, "n_folds": len(g), "oof_windows": len(p),
                     "oof_accuracy": accuracy_score(p["y"], p["pred"]),
                     "oof_macro_f1": f1_score(p["y"], p["pred"], average="macro")})
    return pd.DataFrame(rows)


def cv_summary(runs: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    """Per model: fold macro F1 and test macro F1 (mean, std ddof=1) plus pooled OOF."""
    g = runs.groupby("model_type", sort=False)
    out = pd.DataFrame({
        "fold_macro_f1_mean": g["val_macro_f1"].mean(),
        "fold_macro_f1_std": g["val_macro_f1"].std(),
        "test_macro_f1_mean": g["test_macro_f1"].mean(),
        "test_macro_f1_std": g["test_macro_f1"].std(),
        "test_accuracy_mean": g["test_accuracy"].mean(),
    })
    out = oof.set_index("model_type").join(out)
    return out.reindex([m for m in MODEL_ORDER if m in out.index])


def paired_fold_differences(runs: pd.DataFrame, a: str, b: str,
                            col: str = "val_macro_f1") -> pd.Series:
    """Per-fold ``a - b`` on the same held-out subjects (positive: a better)."""
    wide = runs.pivot(index="fold", columns="model_type", values=col)
    return (wide[a] - wide[b]).dropna()


def fold_rank_agreement(runs: pd.DataFrame) -> dict:
    """How often the fold winner (by held-out macro F1) is also the test winner."""
    val = runs.pivot(index="fold", columns="model_type", values="val_macro_f1")
    test = runs.pivot(index="fold", columns="model_type", values="test_macro_f1")
    val_best, test_best = val.idxmax(axis=1), test.idxmax(axis=1)
    return {"folds": int(len(val)), "same_winner": int((val_best == test_best).sum()),
            "fold_winners": val_best.tolist(), "test_winners": test_best.tolist()}

