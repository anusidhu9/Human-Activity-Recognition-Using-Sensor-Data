"""Stage 12: nested subject cross-validation.

Outer loop: the Stage 9 subject folds. Outer fold k is scored once and never used
for any decision. Inner loop: fold (k+1) mod K is the inner validation set and the
remaining folds are the inner training set. On that split every candidate of the
model's search space is trained (torch: with early stopping on inner validation)
and the best inner-validation macro F1 is selected. The selected configuration is
then refit on all outer-training subjects (inner train + inner validation):
* RF    - the selected grid point, refit on the larger set;
* torch - the selected config, trained for the selected number of epochs with the
          learning-rate schedule of its inner run replayed (``fit_fixed``).
That final model is scored on outer fold k and on the test set.

All state lives in one JSON file, written after every unit, so a run can resume.
Scores of inner candidates on the outer fold are recorded for information only;
selection reads inner-validation scores and nothing else.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from har.config import RFConfig
from har.data.pipeline import prepare_data
from har.models.random_forest import build_random_forest
from har.training.search_spaces import torch_candidates
from har.training.torch_trainer import (
    build_model, fit, fit_fixed, lr_schedule_from_history, predict_proba,
)
from har.utils import Timer, set_seed


def inner_val_fold(k: int, n_folds: int) -> int:
    return (k + 1) % n_folds


def rf_candidates(cfg: RFConfig | None = None) -> dict[str, dict]:
    cfg = cfg or RFConfig()
    keys = list(cfg.grid)
    return {",".join(f"{k}={v}" for k, v in zip(keys, vals)): dict(zip(keys, vals))
            for vals in itertools.product(*(cfg.grid[k] for k in keys))}


def _macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro"))


class NestedState:
    """The JSON results file: inner candidate scores and final models per (model, fold)."""

    def __init__(self, path: Path, folds: list[list[int]], seed: int):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data["folds"] != folds or self.data["seed"] != seed:
                raise SystemExit(f"{self.path} was made with other folds/seed - move it away")
        else:
            self.data = {"seed": seed, "folds": folds, "inner": {}, "final": {}}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1))

    def inner(self, model: str, k: int) -> dict:
        return {key.split("|")[2]: v for key, v in self.data["inner"].items()
                if key.startswith(f"{model}|{k}|")}

    def set_inner(self, model: str, k: int, name: str, rec: dict) -> None:
        self.data["inner"][f"{model}|{k}|{name}"] = rec
        self.save()

    def final(self, model: str, k: int) -> dict | None:
        return self.data["final"].get(f"{model}|{k}")

    def set_final(self, model: str, k: int, rec: dict) -> None:
        self.data["final"][f"{model}|{k}"] = rec
        self.save()


def run_outer_fold(model: str, k: int, state: NestedState, seed: int,
                   device: torch.device | None = None, train=None, test=None,
                   log=print) -> dict:
    """Inner selection + final refit for one (model, outer fold); skips finished units."""
    folds = state.data["folds"]
    outer, inner_val = folds[k], folds[inner_val_fold(k, len(folds))]
    rep = "features" if model == "rf" else "windows"
    inner_data = prepare_data(rep, val_subjects=inner_val, holdout_subjects=outer,
                              train=train, test=test)
    candidates = rf_candidates() if model == "rf" else torch_candidates(model)
    if model != "rf":
        torch.set_num_threads(next(iter(candidates.values())).train.num_threads)

    # ---- inner loop: train every candidate on inner train, score on inner validation
    done = state.inner(model, k)
    for name, cand in candidates.items():
        if name in done:
            continue
        set_seed(seed)
        with Timer() as t:
            if model == "rf":
                est = build_random_forest(RFConfig(), seed, **cand)
                est.fit(inner_data.X_train, inner_data.y_train)
                predict = est.predict
                rec = {"val_macro_f1": _macro_f1(inner_data.y_val, predict(inner_data.X_val))}
            else:
                net = build_model(model, cand)
                res = fit(net, inner_data, cand.train, seed, device, verbose=False)
                predict = lambda X, net=net: predict_proba(net, X, device).argmax(1) + 1  # noqa: E731
                rec = {"val_macro_f1": res.best_val_f1, "best_epoch": res.best_epoch,
                       "epochs_run": res.epochs_run,
                       "lr_schedule": lr_schedule_from_history(res.history, res.best_epoch,
                                                               cand.train.lr)}
        rec.update(train_time_s=t.elapsed,
                   info_outer_macro_f1=_macro_f1(inner_data.y_holdout,
                                                 predict(inner_data.X_holdout)))
        state.set_inner(model, k, name, rec)
        log(f"  {model} outer {k} inner {name:28s} inner-val F1 {rec['val_macro_f1']:.4f}"
            + (f" (epoch {rec['best_epoch']}/{rec['epochs_run']})" if model != "rf" else "")
            + f" {t.elapsed:.0f}s")

    # ---- selection (inner validation only) and final refit on all outer-training subjects
    if state.final(model, k) is not None:
        return state.final(model, k)
    scores = state.inner(model, k)
    selected = max(candidates, key=lambda n: scores[n]["val_macro_f1"])  # ties: first listed
    final_data = prepare_data(rep, val_subjects=[], holdout_subjects=outer,
                              train=train, test=test)
    set_seed(seed)
    if model == "rf":
        est = build_random_forest(RFConfig(), seed, **candidates[selected])
        with Timer() as t:
            est.fit(final_data.X_train, final_data.y_train)
        outer_pred, test_pred, train_time = (est.predict(final_data.X_holdout),
                                             est.predict(final_data.X_test), t.elapsed)
        epochs = None
    else:
        cfg = candidates[selected]
        net = build_model(model, cfg)
        schedule = scores[selected]["lr_schedule"]
        train_time = fit_fixed(net, final_data.X_train, final_data.y_train, cfg.train, seed,
                               device, schedule)
        outer_pred = predict_proba(net, final_data.X_holdout, device).argmax(1) + 1
        test_pred = predict_proba(net, final_data.X_test, device).argmax(1) + 1
        epochs = len(schedule)
    rec = {"selected": selected, "epochs": epochs, "train_time_s": train_time,
           "n_train_windows": int(len(final_data.y_train)),
           "outer_subjects": outer, "inner_val_subjects": inner_val,
           "outer_rows": final_data.holdout_rows.tolist(),
           "outer_true": final_data.y_holdout.tolist(), "outer_pred": outer_pred.tolist(),
           "test_pred": test_pred.tolist(),
           "outer_macro_f1": _macro_f1(final_data.y_holdout, outer_pred),
           "test_macro_f1": _macro_f1(final_data.y_test, test_pred)}
    state.set_final(model, k, rec)
    log(f"  {model} outer {k} FINAL {selected} -> outer F1 {rec['outer_macro_f1']:.4f}, "
        f"test F1 {rec['test_macro_f1']:.4f}")
    return rec


# ------------------------------------------------------------------------- summary
def nested_fold_table(state_data: dict) -> pd.DataFrame:
    rows = []
    for key, r in state_data["final"].items():
        model, k = key.split("|")
        rows.append({"model_type": model, "fold": int(k), "selected": r["selected"],
                     "epochs": r["epochs"], "outer_macro_f1": r["outer_macro_f1"],
                     "test_macro_f1": r["test_macro_f1"], "train_time_s": r["train_time_s"]})
    return pd.DataFrame(rows).sort_values(["model_type", "fold"]).reset_index(drop=True)


def nested_pooled(state_data: dict) -> pd.DataFrame:
    """Out-of-fold scores per model with every training window predicted exactly once."""
    out = []
    models = sorted({key.split("|")[0] for key in state_data["final"]})
    for m in models:
        recs = [r for key, r in state_data["final"].items() if key.startswith(f"{m}|")]
        rows = np.concatenate([r["outer_rows"] for r in recs])
        if len(rows) != len(set(rows.tolist())):
            raise RuntimeError(f"{m}: a window is in more than one outer fold")
        y = np.concatenate([r["outer_true"] for r in recs])
        p = np.concatenate([r["outer_pred"] for r in recs])
        out.append({"model_type": m, "n_folds": len(recs), "oof_windows": len(y),
                    "oof_accuracy": float(accuracy_score(y, p)), "oof_macro_f1": _macro_f1(y, p)})
    return pd.DataFrame(out)
