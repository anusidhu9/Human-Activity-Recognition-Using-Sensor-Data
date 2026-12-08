"""Stage 8: pull the numbers the figures need from SQL and the checkpoint folders.

Every function takes the experiment ids chosen by ``evaluation.compare.select_runs``,
so the figures use exactly the runs that went into the multi-seed table.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from har.config import ACTIVITY_LABELS, NUM_CLASSES


def _ids(experiment_ids) -> str:
    ids = [int(i) for i in experiment_ids]
    if not ids:
        raise ValueError("no experiment ids given")
    return ",".join(map(str, ids))


def confusion_counts(engine: Engine, experiment_ids, eval_split: str = "test") -> np.ndarray:
    """6x6 confusion counts (rows = true, cols = predicted, official id order), summed over runs."""
    with engine.connect() as c:
        rows = c.execute(text(
            f"SELECT true_activity_id, pred_activity_id, SUM(n) FROM v_confusion_matrix "
            f"WHERE experiment_id IN ({_ids(experiment_ids)}) AND eval_split = :s "
            f"GROUP BY true_activity_id, pred_activity_id"), {"s": eval_split}).all()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p, n in rows:
        cm[t - 1, p - 1] = n
    return cm


def per_class_metric(engine: Engine, experiment_ids, metric: str = "f1",
                     eval_split: str = "test") -> pd.DataFrame:
    """Long table: experiment_id, activity_id, activity, value."""
    with engine.connect() as c:
        df = pd.DataFrame(c.execute(text(
            f"SELECT experiment_id, activity_id, value FROM metrics "
            f"WHERE experiment_id IN ({_ids(experiment_ids)}) AND eval_split = :s "
            f"AND metric_name = :m AND activity_id IS NOT NULL"),
            {"s": eval_split, "m": metric}).mappings().all(),
            columns=["experiment_id", "activity_id", "value"])
    df["activity"] = df["activity_id"].map(ACTIVITY_LABELS)
    return df


def per_subject_accuracy(engine: Engine, experiment_ids, eval_split: str = "test") -> pd.DataFrame:
    """Long table: experiment_id, subject_id, n, accuracy."""
    with engine.connect() as c:
        return pd.DataFrame(c.execute(text(
            f"SELECT experiment_id, subject_id, n, accuracy FROM v_per_subject_accuracy "
            f"WHERE experiment_id IN ({_ids(experiment_ids)}) AND eval_split = :s "
            f"ORDER BY subject_id"), {"s": eval_split}).mappings().all(),
            columns=["experiment_id", "subject_id", "n", "accuracy"])


def training_histories(engine: Engine, experiment_ids, root: Path) -> pd.DataFrame:
    """Per-epoch history of torch runs (read from <checkpoint>/history.json).

    Runs without a history file (the Random Forest) are skipped.
    """
    with engine.connect() as c:
        rows = c.execute(text(
            f"SELECT experiment_id, model_type, seed, checkpoint_path FROM experiments "
            f"WHERE experiment_id IN ({_ids(experiment_ids)})")).all()
    frames = []
    for exp_id, model, seed, ckpt in rows:
        path = Path(root) / ckpt / "history.json" if ckpt else None
        if path is None or not path.exists():
            continue
        h = pd.DataFrame(json.loads(path.read_text())["history"])
        h.insert(0, "experiment_id", exp_id)
        h.insert(1, "model_type", model)
        h.insert(2, "seed", seed)
        frames.append(h)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
