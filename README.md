# Human Activity Recognition Using Sensor Data

Classifying six activities (walking, walking upstairs, walking downstairs, sitting,
standing, laying) from smartphone accelerometer and gyroscope signals in the
[UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

Three models are compared on the official subject-independent train/test split:

| Model | Input |
|---|---|
| Random Forest (baseline) | 561 engineered features per window |
| 1D CNN | raw inertial window, 9 channels x 128 timesteps |
| LSTM | raw inertial window, 128 timesteps x 9 channels |

Experiments, predictions, metrics and error analysis are stored in a normalized
SQLite database (SQLAlchemy).

> **Status:** work in progress, built in stages. Stages 0-7 are done (environment, dataset, SQLite database, data pipeline,
> Random Forest, 1D CNN, LSTM, multi-seed comparison). Figures and the full write-up
> follow in Stage 8.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Linux/macOS)
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
pip install -e .
pytest

python scripts/download_data.py   # downloads + extracts UCI HAR into data/raw/ (skips if present)
python scripts/inspect_data.py    # shapes, class balance, subject split checks
python scripts/build_db.py        # creates db/har.sqlite with dataset/sample metadata (refuses to overwrite)
python scripts/train.py --model rf --seed 42
python scripts/train.py --model cnn --seed 42   # add --device cuda/cpu to force a device
python scripts/tune_lstm.py --seed 42            # validation-only LSTM search -> artifacts/tuning/
python scripts/train.py --model lstm --seed 42   # uses the tuned defaults
python scripts/run_seeds.py        # rf, cnn, lstm x seeds 42-44 (resumable; skips runs already in the DB)
python scripts/compare_models.py   # mean ± std table -> artifacts/results/multiseed_{runs,summary}.csv
```

## Multi-seed comparison (Stage 7)

Each model trained with its default configuration on seeds 42, 43 and 44, using the same
data split as below (selection on the 4 validation subjects, one evaluation on the
2,947-window test set). Values are mean ± sample std over the 3 seeds; error counts
are the mean per run. CPU, 4 threads. Per-run numbers: `artifacts/results/multiseed_runs.csv`.

| Model | Test accuracy | Macro F1 | Val macro F1 | Train time (s) | Inference (ms/window) | Errors: within static / within dynamic / static vs dynamic |
|---|---|---|---|---|---|---|
| Random Forest | 0.9080 ± 0.0024 | 0.9056 ± 0.0025 | 0.9231 ± 0.0032 | 17 ± 5 | 0.123 ± 0.005 | 126 / 145 / 0 |
| **1D CNN** | **0.9144 ± 0.0077** | **0.9140 ± 0.0074** | 0.9177 ± 0.0019 | 142 ± 105 | 0.121 ± 0.004 | 171 / 55 / 26 |
| LSTM (tuned) | 0.8906 ± 0.0019 | 0.8899 ± 0.0023 | 0.9002 ± 0.0016 | 155 ± 20 | 0.347 ± 0.014 | 159 / 111 / 53 |

- **The CNN has the best mean test score, but it is not clearly ahead of the RF.** The gap
  is 0.006 accuracy, which is smaller than the CNN's own seed-to-seed spread (0.906 to 0.922).
  The CNN beat the RF on seeds 43 and 44, and the RF won seed 42 (0.9097 vs 0.9063). On validation the
  RF is ahead (0.923 vs 0.918), so validation would have chosen the RF.
- **The LSTM is last on every seed**, about 0.02 below the other two, and it is ~3x slower
  at inference.
- **The models make different kinds of mistakes.** The RF never confuses a static activity
  with a dynamic one, but it mixes up the three walking types. The CNN largely fixes the
  walking-type errors (145 → 55) but makes more sitting vs standing errors and some
  static vs dynamic errors.
- **Training time is noisy.** CNN seed 42 took 263 s against 74 and 88 s for the other seeds,
  even though seed 44 ran more epochs (28 vs 23). It was the first torch run of the session, so
  warm-up or other load on the machine is the likely cause. Treat the time columns as rough.

**Reproducibility note.** The environment was rebuilt (Python 3.12, PyTorch 2.15 CPU) before
these runs. Seed 42 reproduces the Random Forest exactly, but not the CNN (0.9063 vs 0.9250 below)
or the LSTM (0.8907 vs 0.8948), even with seeding and deterministic mode on: PyTorch results are
only reproducible within the same build and hardware. The single-seed table below is kept as the
Stage 4-6 record. The multi-seed table above is the comparison to use.

## Single-seed results (Stages 4-6)

Single run, seed 42. Trained on 5,952 windows from 17 subjects, model selected on
4 held-out training subjects (3, 16, 22, 23), evaluated once on the official test set
(2,947 windows, 9 unseen subjects). CPU, 4 threads.

| Model | Test accuracy | Macro F1 | Train time | Inference |
|---|---|---|---|---|
| Random Forest (300 trees, max_features=sqrt, min_samples_leaf=5) | 0.9097 | 0.9073 | 14.2 s | 0.063 ms/window |
| 1D CNN (3 conv blocks, 127k params, best epoch 23 of 33) | 0.9250 | 0.9253 | 206.1 s | 0.384 ms/window |
| LSTM, untuned (2 layers x 64, last-step, 53k params, best epoch 9 of 19) | 0.8616 | 0.8606 | 202.9 s | 0.404 ms/window |
| **LSTM, tuned** (bidirectional, mean-pooled, dropout 0.5, 139k params, best epoch 14 of 24) | 0.8948 | 0.8947 | 912.3 s | 1.464 ms/window |

Random Forest errors stay almost entirely within a group: sitting vs standing (128) and
among the three walking types (138), with no static vs dynamic confusions. The CNN
almost removes the walking-type errors (35) but confuses sitting and standing more often (156),
and makes 30 static vs dynamic errors (walking upstairs vs sitting) that the RF never makes.
LAYING is perfect for both.

**LSTM tuning.** The untuned LSTM overfit early. Four alternatives were scored on the
validation subjects only (`artifacts/tuning/lstm_s42.json`); the test set was not used:

| Candidate | Val macro F1 |
|---|---|
| bidirectional + mean pooling + dropout 0.5 (selected) | 0.9084 |
| mean pooling, lr 5e-4 | 0.9032 |
| mean pooling | 0.9023 |
| bidirectional + mean pooling | 0.8945 |
| untuned default (last-step pooling) | 0.8790 |

Averaging the LSTM outputs over time instead of using only the last step gave most
of the gain. The top three candidates are within 0.006 of each other, which is about
the size of seed-to-seed noise. The tuned LSTM improves test accuracy from 0.862 to
0.895 and cuts static vs dynamic errors from 120 to 69. It is still behind the CNN, and it
is the slowest model (912 s to train, 1.46 ms/window).
CNN and LSTM training time includes the per-epoch validation passes.
These are single-seed numbers; on validation the RF scored slightly higher (macro F1 0.920 vs
0.917). See the multi-seed comparison above for the ranking.
