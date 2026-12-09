"""Hyperparameter candidates searched for each model, in one place.

Used by scripts/tune_lstm.py (Stage 6b), scripts/tune_cnn.py (Stage 11) and the
nested cross-validation (Stage 12), so all three search exactly the same space.
The RF grid lives in ``RFConfig.grid``.
"""

from __future__ import annotations

from dataclasses import replace

from har.config import CNNConfig, LSTMConfig

# ---------------------------------------------------------------------------- CNN
# the Stage 5 configuration (still CNNConfig's default; Stage 11 found nothing better)
CNN_BASE = CNNConfig(channels=(64, 128, 128), kernel_size=5, dropout=0.3)

CNN_ALTERNATIVES = {
    "kernel7": replace(CNN_BASE, kernel_size=7),
    "kernel9": replace(CNN_BASE, kernel_size=9),
    "dropout0.5": replace(CNN_BASE, dropout=0.5),
    "wide_last256": replace(CNN_BASE, channels=(64, 128, 256)),
    "lr5e-4": replace(CNN_BASE, train=replace(CNN_BASE.train, lr=5e-4)),
    "wd1e-3": replace(CNN_BASE, train=replace(CNN_BASE.train, weight_decay=1e-3)),
}

# --------------------------------------------------------------------------- LSTM
# the original untuned setting (experiment 3); LSTMConfig's defaults are the Stage 6b winner
LSTM_UNTUNED = LSTMConfig(dropout=0.3, bidirectional=False, pool="last")

LSTM_ALTERNATIVES = {
    "mean_pool": replace(LSTM_UNTUNED, pool="mean"),
    "bi_mean_pool": replace(LSTM_UNTUNED, pool="mean", bidirectional=True),
    "mean_pool_lr5e-4": replace(LSTM_UNTUNED, pool="mean",
                                train=replace(LSTM_UNTUNED.train, lr=5e-4)),
    "bi_mean_pool_dropout0.5": replace(LSTM_UNTUNED, pool="mean", bidirectional=True,
                                       dropout=0.5),
}


def torch_candidates(model_type: str) -> dict:
    """Every configuration a nested-CV inner loop chooses from, starting point included."""
    if model_type == "cnn":
        return {"baseline": CNN_BASE, **CNN_ALTERNATIVES}
    if model_type == "lstm":
        return {"untuned": LSTM_UNTUNED, **LSTM_ALTERNATIVES}
    raise ValueError(f"no torch search space for {model_type!r}")
