# Human Activity Recognition Using Sensor Data

Classifying six activities (walking, walking upstairs, walking downstairs, sitting,
standing, laying) from smartphone accelerometer and gyroscope signals in the
[UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
A Random Forest on engineered features is compared with a 1D CNN and an LSTM on raw
signal windows, over three seeds, on people the models never saw during training.
Every run, prediction and metric is logged to a SQLite database.

## Key findings

- **The 1D CNN and the Random Forest are effectively tied.** The CNN has the best mean test
  macro F1 (0.914 vs 0.906), but the gap is smaller than the CNN's own spread across seeds,
  the RF won one of the three seeds, and validation ranks the RF first.
- **The LSTM is last on every seed** (test macro F1 0.890) and is about 3x slower at inference.
- **The models fail in different places.** The RF confuses the three walking types but never
  mistakes a still activity for a moving one. The CNN almost removes the walking-type errors
  but confuses sitting with standing more often, and both deep models occasionally label
  lying down as walking upstairs.
- **Who the person is matters more than which model is used.** Test accuracy ranges from
  0.58 to 1.00 across the 9 test subjects, while the models differ by 0.07 on the same
  subject on average. On subjects 9 and 10 both deep models fall well behind the RF.

## Data and evaluation protocol

- **Dataset:** 30 volunteers, a waist-mounted smartphone sampled at 50 Hz, cut into 2.56 s
  windows (128 samples, 50% overlap). The official split puts 21 subjects (7,352 windows) in
  training and 9 different subjects (2,947 windows) in test, so every test score is on unseen people.
- **Validation:** 4 whole training subjects (3, 16, 22, 23) are held out for model selection,
  early stopping and the RF grid search; models train on the other 17 subjects (5,952 windows).
  Splitting by subject rather than by window keeps windows of the same person out of both sides.
- **Test set:** used once per run, only for the final report. No setting was chosen on it.
- **Seeds:** 42, 43 and 44 for every model. Numbers are mean ± sample std over the 3 seeds.
- **Hardware:** CPU, 4 threads for all models so timings are comparable.

| Model | Input | Size |
|---|---|---|
| Random Forest (baseline) | 561 engineered features per window (from the dataset) | 300 trees, `max_features` and `min_samples_leaf` picked per seed on validation |
| 1D CNN | raw window, 128 timesteps x 9 channels (body acc, gyro, total acc; standardized on training rows) | 3 conv blocks + global average pooling, 127k parameters |
| LSTM | same raw window | 2-layer bidirectional LSTM (64 units), mean-pooled over time, dropout 0.5, 139k parameters |

The CNN and LSTM share one training setup: AdamW (lr 1e-3, weight decay 1e-4, halved when validation
macro F1 stalls for 4 epochs), batch 64, up to 60 epochs, early stopping on validation macro F1 with
patience 10. The LSTM also clips gradients at norm 1. The LSTM settings came from a
validation-only search (see the appendix).

## Results

Test set, mean ± std over seeds 42-44. Error counts are the mean per run.
Per-run numbers: [`artifacts/results/multiseed_runs.csv`](artifacts/results/multiseed_runs.csv).

| Model | Test accuracy | Macro F1 | Val macro F1 | Train time (s) | Inference (ms/window) | Errors: within static / within dynamic / static vs dynamic |
|---|---|---|---|---|---|---|
| Random Forest | 0.9080 ± 0.0024 | 0.9056 ± 0.0025 | **0.9231 ± 0.0032** | 17 ± 5 | 0.123 ± 0.005 | 126 / 145 / 0 |
| **1D CNN** | **0.9144 ± 0.0077** | **0.9140 ± 0.0074** | 0.9177 ± 0.0019 | 142 ± 105 | 0.121 ± 0.004 | 171 / 55 / 26 |
| LSTM (tuned) | 0.8906 ± 0.0019 | 0.8899 ± 0.0023 | 0.9002 ± 0.0016 | 155 ± 20 | 0.347 ± 0.014 | 159 / 111 / 53 |

![Validation and test macro F1 per seed](artifacts/figures/model_comparison.png)

Validation and test disagree about the top two. On the 4 validation subjects the RF is ahead
on all three seeds, while on the 9 test subjects the CNN wins seeds 43 and 44 and the RF wins
seed 42 (0.9097 vs 0.9063 accuracy). The CNN's test score also varies three times as much
between seeds as the RF's. With only 3 seeds, the honest reading is a tie between the CNN and
the RF, with the LSTM clearly behind. The RF gets there at a fraction of the training cost
(17 s vs ~140 s), but it relies on 561 hand-engineered features, while the CNN learns from the
raw signal.

Training time is noisy: CNN seed 42 took 263 s against 74 and 88 s for the other seeds, even
though seed 44 ran more epochs. It was the first torch run of the session, so treat the time
columns as rough. CNN and LSTM training time includes the per-epoch validation passes.

### Where the models go wrong

![Row-normalised test confusion matrices, pooled over seeds](artifacts/figures/confusion_matrices.png)

![Per-activity test F1](artifacts/figures/per_class_f1.png)

- **Sitting vs standing is the hardest pair for every model.** The CNN labels 25% of sitting
  windows as standing (RF 15%, LSTM 17%). Both are still postures with the phone at the waist,
  so the signals differ mostly in small gravity-angle changes. The RF's engineered features
  include 7 such angles explicitly, which is the likely reason it does best here.
- **The RF's weakness is the walking types.** It mistakes 10% of upstairs windows for walking
  and 12% of downstairs windows for upstairs. The CNN, which sees the raw waveform, reduces
  those errors from 145 to 55 per run and has the best F1 on all three walking classes.
- **Only the deep models cross between still and moving activities.** Both label some
  lying-down windows as walking upstairs (CNN 2%, LSTM 5%), and the LSTM also scatters sitting
  windows into the walking classes. The RF never makes this kind of error, which a downstream
  application would likely find the most jarring.
- **The LSTM's walking errors go mostly toward downstairs** (8% of walking and 10% of upstairs
  windows), which is its main gap to the CNN.

### Differences between people

![Per-subject test accuracy](artifacts/figures/per_subject_accuracy.png)

Accuracy varies more between test subjects than between models. On subject 24 all three models
are at or near 100%; on subject 10 the RF reaches 0.80, the CNN 0.66 and the LSTM 0.58. Subjects
9 and 10 are where the deep models fall behind the RF, while on subject 18 the CNN is clearly
better (0.97 vs 0.85). The two model families generalise to new people differently, and a 9-subject
test set is small enough that one or two unusual people move the overall ranking.

### Training behaviour

![Validation macro F1 per epoch](artifacts/figures/training_curves.png)

The CNN is already at about 0.90 validation macro F1 after one epoch and then fluctuates around
0.91, peaking at epochs 13-18. The LSTM starts lower (0.71-0.82), climbs over the first few
epochs and peaks earlier (epochs 4-8) at a lower level. Neither curve shows a late upward trend
that a longer budget would capture, and every run stopped early, well before the 60-epoch limit.

## Limitations

- **Three seeds is not many.** The standard deviations are estimates from 3 values, and the
  CNN-RF gap is within them. More seeds would be needed to separate the two.
- **The validation set is 4 people, and the same 4 for every seed.** The seed changes model
  initialisation and batch order, not the split. Validation and test disagree about the top
  model, which suggests 4 subjects are too few to select reliably between close models.
  Subject-level cross-validation would be more reliable.
- **The test set is 9 people.** Per-subject accuracy shows that individual subjects move the
  result, so the ranking may not carry over to a different population.
- **Tuning effort was uneven.** The LSTM had a small validation-only search and the RF a 4-point
  grid; the CNN used one fixed configuration. The CNN may have more headroom than shown.
- **PyTorch results depend on the build.** After the environment was rebuilt (Python 3.12,
  PyTorch 2.15 CPU), seed 42 reproduced the RF exactly but not the CNN (0.9063 vs 0.9250 in
  Stage 5) or the LSTM (0.8907 vs 0.8948), despite seeding and deterministic mode. Results are
  reproducible within one build and machine, not across them.
- **Timings come from one CPU machine** with other work running and are only indicative.

## Reproduce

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
python scripts/tune_lstm.py --seed 42   # optional: validation-only LSTM search -> artifacts/tuning/
python scripts/run_seeds.py       # rf, cnn, lstm x seeds 42-44 (resumable; skips runs already in the DB)
python scripts/compare_models.py  # mean ± std table -> artifacts/results/multiseed_{runs,summary}.csv
python scripts/make_figures.py    # figures -> artifacts/figures/

python scripts/train.py --model cnn --seed 42   # a single run; add --device cuda/cpu to force a device
```

Everything was developed with Python 3.12. `numpy` is pinned below 2.2 to keep earlier results
reproducible.

## Project layout

```
src/har/
  config.py        paths, dataset constants, seeds, model and training configs
  data/            download, loaders, preprocessing, subject-grouped split, pipeline
  db/              SQLAlchemy schema + views, ingestion, repository helpers
  models/          random_forest.py, cnn1d.py, lstm.py
  training/        sklearn and torch runners (training, evaluation, SQL logging)
  evaluation/      metrics, error categories, multi-seed comparison
  viz/             figure data queries and matplotlib figures
scripts/           command-line entry points (see Reproduce)
tests/             65 tests on a synthetic dataset laid out like UCI HAR
artifacts/         figures, results CSVs, tuning results (checkpoints and logs are not committed)
```

**Database (`db/har.sqlite`).** Sensor data stays on disk; SQL stores dataset metadata
(`datasets`, `data_files` with SHA-256 hashes, `subjects`, `activities`, one `samples` row per
window) and results (`experiments` with config, seed, timings and checkpoint path; `metrics` in
long format; `predictions` and `prediction_probs` per window; `error_annotations` with the error
category). Views `v_predictions_with_truth`, `v_misclassified`, `v_confusion_matrix` and
`v_per_subject_accuracy` derive the analysis tables; the figures are drawn from them.

## Appendix: single-seed results and LSTM tuning (Stages 4-6)

These numbers come from the original environment, before the rebuild described under Limitations.
They are kept as a record of how the models were developed. Use the multi-seed results above for comparison.

Single run, seed 42, same split and protocol.

| Model | Test accuracy | Macro F1 | Train time | Inference |
|---|---|---|---|---|
| Random Forest (300 trees, max_features=sqrt, min_samples_leaf=5) | 0.9097 | 0.9073 | 14.2 s | 0.063 ms/window |
| 1D CNN (3 conv blocks, 127k params, best epoch 23 of 33) | 0.9250 | 0.9253 | 206.1 s | 0.384 ms/window |
| LSTM, untuned (2 layers x 64, last-step, 53k params, best epoch 9 of 19) | 0.8616 | 0.8606 | 202.9 s | 0.404 ms/window |
| **LSTM, tuned** (bidirectional, mean-pooled, dropout 0.5, 139k params, best epoch 14 of 24) | 0.8948 | 0.8947 | 912.3 s | 1.464 ms/window |

**LSTM tuning.** The untuned LSTM overfit early. Four alternatives were scored on the
validation subjects only (`artifacts/tuning/lstm_s42.json`); the test set was not used:

| Candidate | Val macro F1 |
|---|---|
| bidirectional + mean pooling + dropout 0.5 (selected) | 0.9084 |
| mean pooling, lr 5e-4 | 0.9032 |
| mean pooling | 0.9023 |
| bidirectional + mean pooling | 0.8945 |
| untuned default (last-step pooling) | 0.8790 |

Averaging the LSTM outputs over time instead of using only the last step gave most of the
gain. The top three candidates are within 0.006 of each other, about the size of seed-to-seed
noise. The tuned LSTM improved test accuracy from 0.862 to 0.895 and cut static vs dynamic
errors from 120 to 69.
