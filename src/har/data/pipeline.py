"""One entry point that turns the dataset into model-ready train/val/test arrays.

Every model calls ``prepare_data`` with its input representation, so all three
models get exactly the same rows, the same validation subjects and the same
test set - only the representation differs:

* ``"features"`` -> (N, 561) engineered features, used as-is (already in [-1, 1])
* ``"windows"``  -> (N, 128, 9) raw signals, standardized per channel on train rows

Labels keep the official ids 1-6. ``*_rows`` are row indices into the official
split files; combine them with ``repository.sample_ids`` to store predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from har.config import N_VAL_SUBJECTS, SEED
from har.data.loaders import load_cached_split
from har.data.preprocess import ChannelStandardizer
from har.data.splits import subject_val_split

REPRESENTATIONS = {"features": "features_561", "windows": "windows_128x9"}


@dataclass
class PreparedData:
    representation: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_rows: np.ndarray  # rows of the official *train* split
    val_rows: np.ndarray  # rows of the official *train* split
    test_rows: np.ndarray  # rows of the official *test* split
    val_subjects: list[int]
    standardizer: ChannelStandardizer | None
    # optional third group of training-split subjects kept out of train and val
    # (the outer fold of nested cross-validation); standardized with train statistics
    holdout_subjects: list[int] = field(default_factory=list)
    holdout_rows: np.ndarray | None = None
    X_holdout: np.ndarray | None = None
    y_holdout: np.ndarray | None = None


def prepare_data(representation: str, n_val_subjects: int = N_VAL_SUBJECTS,
                 split_seed: int = SEED, train=None, test=None,
                 val_subjects: list[int] | None = None,
                 holdout_subjects: list[int] | None = None) -> PreparedData:
    """Build train/val/test arrays. ``train``/``test`` can be passed in (used by tests).

    ``val_subjects`` fixes the validation subjects explicitly (one cross-validation
    fold; an empty list means no validation rows); otherwise they are drawn by
    ``subject_val_split``. ``holdout_subjects`` are removed from training and
    returned separately (nested cross-validation).
    """
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {list(REPRESENTATIONS)}")
    train = train if train is not None else load_cached_split("train")
    test = test if test is not None else load_cached_split("test")

    known = set(np.unique(train.subjects).tolist())
    holdout_subjects = sorted(int(s) for s in (holdout_subjects or []))
    if set(holdout_subjects) - known:
        raise ValueError(f"holdout subjects not in the training split: "
                         f"{sorted(set(holdout_subjects) - known)}")
    is_hold = np.isin(train.subjects, holdout_subjects)
    if val_subjects is None:
        if holdout_subjects:
            raise ValueError("pass val_subjects explicitly together with holdout_subjects")
        train_rows, val_rows, val_subjects = subject_val_split(train.subjects, n_val_subjects,
                                                               split_seed)
    else:
        val_subjects = sorted(int(s) for s in val_subjects)
        unknown = set(val_subjects) - known
        if unknown:
            raise ValueError(f"validation subjects not in the training split: {sorted(unknown)}")
        if set(val_subjects) & set(holdout_subjects):
            raise ValueError("a subject cannot be in both validation and holdout")
        is_val = np.isin(train.subjects, val_subjects)
        is_train = ~is_val & ~is_hold
        if not is_train.any():
            raise ValueError("no training subjects left")
        train_rows, val_rows = np.flatnonzero(is_train), np.flatnonzero(is_val)
    holdout_rows = np.flatnonzero(is_hold)
    test_rows = np.arange(len(test))

    standardizer = None
    if representation == "features":
        X_tr, X_va, X_te, X_ho = (train.features[train_rows], train.features[val_rows],
                                  test.features, train.features[holdout_rows])
    else:
        standardizer = ChannelStandardizer().fit(train.windows[train_rows])  # train rows only
        X_tr = standardizer.transform(train.windows[train_rows])
        X_va = standardizer.transform(train.windows[val_rows])
        X_te = standardizer.transform(test.windows)
        X_ho = standardizer.transform(train.windows[holdout_rows])

    return PreparedData(
        representation=representation,
        X_train=X_tr, y_train=train.labels[train_rows],
        X_val=X_va, y_val=train.labels[val_rows],
        X_test=X_te, y_test=test.labels,
        train_rows=train_rows, val_rows=val_rows, test_rows=test_rows,
        val_subjects=val_subjects, standardizer=standardizer,
        holdout_subjects=holdout_subjects,
        holdout_rows=holdout_rows if holdout_subjects else None,
        X_holdout=X_ho if holdout_subjects else None,
        y_holdout=train.labels[holdout_rows] if holdout_subjects else None,
    )
