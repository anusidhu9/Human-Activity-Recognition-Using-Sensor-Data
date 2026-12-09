"""Stage 11: small CNN hyperparameter search scored on the subject cross-validation folds.

Each candidate changes one setting of the Stage 5 CNN and is trained once per
CV fold (seed 42) with the standard loop (early stopping on the fold's held-out
subjects). Candidates are ranked by mean held-out macro F1 over the 5 folds.
The baseline's fold scores are the Stage 9 runs already in the database, which
used the same folds, seed and training loop.

The test set is never evaluated here. Results go to artifacts/tuning/cnn_cv_s42.json,
written after every run so the search can be stopped and resumed.

    python scripts/tune_cnn.py
"""

import json
from dataclasses import replace

import numpy as np
import torch

from har.config import CV_SEED, PATHS, CNNConfig
from har.data.pipeline import prepare_data
from har.db.schema import get_engine
from har.evaluation.compare import select_runs
from har.evaluation.cv import cv_folds, cv_run_table
from har.training.torch_trainer import build_model, count_parameters, fit
from har.utils import get_device, set_seed

# the Stage 5 configuration (CNNConfig's defaults before this search)
BASE = CNNConfig(channels=(64, 128, 128), kernel_size=5, dropout=0.3)

CANDIDATES = {
    "kernel7": replace(BASE, kernel_size=7),
    "kernel9": replace(BASE, kernel_size=9),
    "dropout0.5": replace(BASE, dropout=0.5),
    "wide_last256": replace(BASE, channels=(64, 128, 256)),
    "lr5e-4": replace(BASE, train=replace(BASE.train, lr=5e-4)),
    "wd1e-3": replace(BASE, train=replace(BASE.train, weight_decay=1e-3)),
}


def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    out_path = PATHS.root / "artifacts" / "tuning" / f"cnn_cv_s{CV_SEED}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    engine = get_engine(PATHS.db_path)
    folds = cv_folds(engine)

    # baseline = the Stage 9 CNN runs (same folds, seed, loop); refuse if they are missing
    base_runs = cv_run_table(engine, models=("cnn",))
    if len(base_runs) != len(folds):
        raise SystemExit("Stage 9 CNN fold runs missing - run scripts/run_cv.py first")
    for k, fold in enumerate(folds):  # make sure each baseline run really is on fold k
        assert len(select_runs(engine, [CV_SEED], ("cnn",), fold)) == 1
    baseline = {"name": "baseline (Stage 5 config)", "config": BASE.to_dict(),
                "fold_macro_f1": base_runs.sort_values("fold")["val_macro_f1"].tolist(),
                "source": "Stage 9 experiments "
                          + ",".join(map(str, base_runs.sort_values("fold")["experiment_id"]))}

    state = _load(out_path) or {"seed": CV_SEED, "folds": folds,
                                "selection_metric": "mean held-out macro F1 over CV folds",
                                "baseline": baseline, "results": []}
    if state["folds"] != folds:
        raise SystemExit(f"{out_path} was made with different folds - move it away first")
    done = {(r["name"], r["fold"]) for r in state["results"]}

    device = get_device()
    torch.set_num_threads(BASE.train.num_threads)
    data_cache = {}
    for name, cfg in CANDIDATES.items():
        for k, fold in enumerate(folds):
            if (name, k) in done:
                continue
            data = data_cache.setdefault(k, prepare_data("windows", val_subjects=fold))
            set_seed(CV_SEED)
            model = build_model("cnn", cfg)
            res = fit(model, data, cfg.train, CV_SEED, device, verbose=False)
            state["results"].append({
                "name": name, "fold": k, "config": cfg.to_dict(),
                "n_params": count_parameters(model), "val_macro_f1": res.best_val_f1,
                "best_epoch": res.best_epoch, "epochs_run": res.epochs_run,
                "train_time_s": res.train_time_s})
            out_path.write_text(json.dumps(state, indent=2))
            print(f"{name:13s} fold {k}: held-out macro F1 {res.best_val_f1:.4f} "
                  f"(epoch {res.best_epoch}/{res.epochs_run}, {res.train_time_s:.0f}s)", flush=True)

    # ---- summary
    base = np.array(baseline["fold_macro_f1"])
    rows = [("baseline", base)]
    for name in CANDIDATES:
        scores = sorted((r["fold"], r["val_macro_f1"]) for r in state["results"]
                        if r["name"] == name)
        rows.append((name, np.array([s for _, s in scores])))
    print("\n== mean held-out macro F1 over folds (wins = folds better than baseline)")
    for name, s in sorted(rows, key=lambda r: -r[1].mean()):
        wins = "" if name == "baseline" else f"  wins {int((s > base).sum())}/{len(s)}"
        print(f"{name:13s} {s.mean():.4f} ± {s.std(ddof=1):.4f}  "
              f"{' '.join(f'{x:.3f}' for x in s)}{wins}")
    best_name, best = max(rows[1:], key=lambda r: r[1].mean())
    selected = best_name if best.mean() > base.mean() else "baseline"
    state["selected"] = selected
    out_path.write_text(json.dumps(state, indent=2))
    print(f"selected: {selected}  ->  {out_path}")


if __name__ == "__main__":
    main()
