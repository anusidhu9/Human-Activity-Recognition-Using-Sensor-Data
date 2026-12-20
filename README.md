# Human Activity Recognition Using Sensor Data

[![tests](https://github.com/anusidhu9/Human-Activity-Recognition-Using-Sensor-Data/actions/workflows/tests.yml/badge.svg)](https://github.com/anusidhu9/Human-Activity-Recognition-Using-Sensor-Data/actions/workflows/tests.yml)

Classifying six activities (walking, walking upstairs, walking downstairs, sitting,
standing, laying) from smartphone accelerometer and gyroscope signals in the
[UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
A Random Forest on engineered features is compared with a 1D CNN and an LSTM on raw
signal windows, on people the models never saw during training: over ten seeds on a fixed
validation split, and with plain and nested 5-fold cross-validation over all training subjects.
Every run, prediction and metric is logged to a SQLite database.

## Key findings

- **The 1D CNN is the strongest model, but by a modest margin.** On the fixed validation split
  it is close to a tie with the Random Forest: test macro F1 0.911 vs 0.905 over 10 seeds, the
  CNN higher on only 6 of 10 seeds (Welch's t-test p = 0.056), and validation favouring the RF
  on 9 of 10. Cross-validation over all 21 training subjects separates them:
  pooled out-of-fold macro F1 0.942 vs 0.914, the CNN ahead on 4 of 5 folds, and on the test set
  each of the 5 CNN fold models scores at least as high as the RF trained on the same subjects.
  The fixed split favoured the RF because 2 of its 4 subjects belong to the one fold the RF wins.
- **The LSTM's strong cross-validation score was selection optimism.** It is second in plain CV
  (0.935) but on the test set it is behind the CNN in all 15 runs and behind the RF in 14 of 15
  (macro F1 0.889 over 10 seeds, 0.901 over the 5 fold models). Nested cross-validation brings its
  CV score down to 0.905, level with the RF and in line with its test score, while the CNN stays
  first (0.929 vs RF 0.897). The LSTM is also about 3x slower at inference.
- **The models fail in different places.** The RF confuses the three walking types but never
  mistakes a still activity for a moving one. The CNN almost removes the walking-type errors
  but confuses sitting with standing more often, and both deep models occasionally label
  lying down as walking upstairs.
- **Who the person is matters more than which model is used.** Test accuracy ranges from
  0.57 to 1.00 across the 9 test subjects, while the models differ by 0.08 on the same
  subject on average. On subjects 9 and 10 both deep models fall well behind the RF.

## Data and evaluation protocol

- **Dataset:** 30 volunteers, a waist-mounted smartphone sampled at 50 Hz, cut into 2.56 s
  windows (128 samples, 50% overlap). The official split puts 21 subjects (7,352 windows) in
  training and 9 different subjects (2,947 windows) in test, so every test score is on unseen people.
- **Validation:** 4 whole training subjects (3, 16, 22, 23) are held out for model selection,
  early stopping and the RF grid search; models train on the other 17 subjects (5,952 windows).
  Splitting by subject rather than by window keeps windows of the same person out of both sides.
- **Test set:** used once per run, only for the final report. No setting was chosen on it.
- **Seeds:** 42-51 for every model (42-44 in Stage 7, 45-51 added in Stage 10). Numbers are mean ±
  sample std over the 10 seeds.
- **Cross-validation (Stage 9):** the 21 training subjects are split into 5 fixed groups of 4-5.
  Each model is trained 5 times (seed 42), each time holding out one group for early stopping,
  the RF grid search and scoring. Every training subject is held out exactly once.
- **Hardware:** CPU, 4 threads for all models so timings are comparable.

| Model | Input | Size |
|---|---|---|
| Random Forest (baseline) | 561 engineered features per window (from the dataset) | 300 trees, `max_features` and `min_samples_leaf` picked per seed on validation |
| 1D CNN | raw window, 128 timesteps x 9 channels (body acc, gyro, total acc; standardized on training rows) | 3 conv blocks + global average pooling, 127k parameters |
| LSTM | same raw window | 2-layer bidirectional LSTM (64 units), mean-pooled over time, dropout 0.5, 139k parameters |

The CNN and LSTM share one training setup: AdamW (lr 1e-3, weight decay 1e-4, halved when validation
macro F1 stalls for 4 epochs), batch 64, up to 60 epochs, early stopping on validation macro F1 with
patience 10. The LSTM also clips gradients at norm 1. The LSTM settings came from a
validation-only search (see the appendix). The CNN settings were checked against six alternatives
in a cross-validation search, and none did better (Stage 11, below).

## Results

Test set, mean ± std over seeds 42-51. Error counts are the mean per run. Times are the median and
range over seeds (see the note below the figure). Per-run numbers:
[`artifacts/results/multiseed_runs.csv`](artifacts/results/multiseed_runs.csv).

| Model | Test accuracy | Macro F1 | Val macro F1 | Train time (s), median [range] | Inference (ms/window), median [range] | Errors: within static / within dynamic / static vs dynamic |
|---|---|---|---|---|---|---|
| Random Forest | 0.9079 ± 0.0028 | 0.9055 ± 0.0028 | **0.9233 ± 0.0021** | 5 [3-20] | 0.021 [0.015-0.126] | 129 / 142 / 0 |
| **1D CNN** | **0.9114 ± 0.0086** | **0.9114 ± 0.0082** | 0.9192 ± 0.0030 | 73 [36-263] | 0.118 [0.082-0.139] | 178 / 58 / 26 |
| LSTM (tuned) | 0.8899 ± 0.0051 | 0.8895 ± 0.0052 | 0.9019 ± 0.0028 | 201 [123-4896] | 0.349 [0.329-0.464] | 161 / 112 / 52 |

![Validation and test macro F1 per seed](artifacts/figures/model_comparison.png)

Validation and test disagree about the top two. On the 4 validation subjects the RF is ahead
on 9 of 10 seeds, while on the 9 test subjects the CNN has the higher mean (0.911 vs 0.905) but
is higher on only 6 of 10 seeds. The CNN's test score also varies three times as much between
seeds as the RF's (std 0.008 vs 0.003; range 0.900-0.921 vs 0.901-0.910). The difference in
means is borderline (Welch's t-test p = 0.056; Mann-Whitney p = 0.24). Adding seeds 45-51 did not
change this picture: on this split the CNN and RF are close to a tie. The LSTM is clearly behind;
its best seed (0.896) is below the worst seed of both other models. Cross-validation (below)
separates the CNN and RF more clearly. The RF needs far less training (median 5 s vs 73 s), but it
relies on 561 hand-engineered features, while the CNN learns from the raw signal.

**The timing columns are only rough.** They are wall-clock times, measured over two sessions with
different load on the machine: the RF trained in 11-20 s and predicted at 0.12 ms/window for seeds
42-44, but in 3-5 s and about 0.02 ms/window for seeds 45-51. During LSTM seeds 49 and 50 the laptop
went into standby, which inflated their recorded times (4,896 s and 622 s; the other LSTM seeds took
123-286 s). Medians are reported for that reason. CNN and LSTM training time includes the per-epoch
validation passes.

### Where the models go wrong

![Row-normalised test confusion matrices, pooled over seeds](artifacts/figures/confusion_matrices.png)

![Per-activity test F1](artifacts/figures/per_class_f1.png)

- **Sitting vs standing is the hardest pair for every model.** The CNN labels 24% of sitting
  windows as standing (RF 15%, LSTM 15%). Both are still postures with the phone at the waist,
  so the signals differ mostly in small gravity-angle changes. The RF's engineered features
  include 7 such angles explicitly, which is the likely reason it does best here.
- **The RF's weakness is the walking types.** It mistakes 9% of upstairs windows for walking
  and 12% of downstairs windows for upstairs. The CNN, which sees the raw waveform, reduces
  those errors from 142 to 58 per run and has the best F1 on all three walking classes.
- **Only the deep models cross between still and moving activities.** Both label some
  lying-down windows as walking upstairs (CNN 1%, LSTM 5%), and the LSTM also scatters sitting
  windows into the walking classes. The RF never makes this kind of error, which a downstream
  application would likely find the most jarring.
- **The LSTM's walking errors go mostly toward downstairs** (9% of walking and 9% of upstairs
  windows), which is its main gap to the CNN.

### Differences between people

![Per-subject test accuracy](artifacts/figures/per_subject_accuracy.png)

Accuracy varies more between test subjects than between models. On subject 24 all three models
are at or near 100%; on subject 10 the RF reaches 0.80, the CNN 0.65 and the LSTM 0.57. Subjects
9 and 10 are where the deep models fall behind the RF, while on subject 18 the CNN is clearly
better (0.97 vs 0.85). The two model families generalise to new people differently, and a 9-subject
test set is small enough that one or two unusual people move the overall ranking.

### Training behaviour

![Validation macro F1 per epoch](artifacts/figures/training_curves.png)

The CNN is already at 0.88-0.91 validation macro F1 after one epoch and then fluctuates around
0.91; the epoch kept varies widely between seeds (6 to 23). The LSTM starts lower (0.60-0.87),
climbs over the first few epochs and peaks at a lower level (epochs 3 to 16). Neither curve shows a late upward trend
that a longer budget would capture, and every run stopped early, well before the 60-epoch limit.

### Subject-level cross-validation (Stage 9)

The fixed validation split is only 4 people. To check whether the ranking depends on that
choice, every model was retrained on 5 folds that together hold out all 21 training subjects.
Per-fold numbers: [`artifacts/results/cv_runs.csv`](artifacts/results/cv_runs.csv).

| Model | Fold macro F1 (held-out subjects, mean ± std) | Pooled out-of-fold macro F1 (all 7,352 training windows) | Test macro F1 (5 fold models, mean ± std) |
|---|---|---|---|
| Random Forest | 0.9166 ± 0.0350 | 0.9136 | 0.9138 ± 0.0090 |
| **1D CNN** | **0.9420 ± 0.0497** | **0.9419** | **0.9327 ± 0.0102** |
| LSTM (tuned) | 0.9335 ± 0.0480 | 0.9348 | 0.9006 ± 0.0099 |

![Macro F1 per cross-validation fold](artifacts/figures/cv_folds.png)

- **The CNN beats the RF on 4 of 5 folds** (by 0.019 to 0.071), and the RF wins only fold 1
  (subjects 11, 14, 16, 23) by 0.028. On the test set, the CNN fold model is at least as good as
  the RF fold model in all 5 pairs (by 0.000 to 0.042). The fixed split (subjects 3, 16, 22, 23)
  takes two subjects from fold 1, which explains why it ranked the RF first in Stage 7.
- **Folds differ more than models do.** The same model's held-out score moves by up to 0.13
  between folds (CNN: 0.861 on fold 1, 0.988 on fold 2), while the gap between the best and
  worst model within a fold is 0.02 to 0.08. This matches the per-subject spread on the test set.
- **The LSTM's weakness is specific to the test subjects.** In CV it beats the RF on 3 of 5 folds
  and comes close to the CNN (0.935 vs 0.942). On the test set it is behind the CNN for every
  fold and behind the RF on 4 of 5.
  Its out-of-fold score is 0.034 above its test score, against 0.009 for the CNN and none for the RF.
  Together with the per-subject figure (subjects 9 and 10), this points to a few test subjects whose
  movement the LSTM handles poorly, rather than to a model that is generally weaker.
- **The RF is the most stable across populations**: its out-of-fold and test scores are the same
  (0.914). The deep models score higher on the training population than on the test population.
- **CV-trained models do better on test than the fixed-split models.** The CNN fold models
  average 0.933 test macro F1 against 0.911 for the 10 fixed-split seeds, and the RF 0.914 against
  0.905. All of these models train on 16-17 subjects, so the held-out group changes the result
  by about as much as the choice between CNN and RF.

This is one seed per fold, and 4 wins out of 5 is not statistically conclusive on its own (a sign
test gives p ≈ 0.38). The case for the CNN rests on the CV result, the test result and the
pooled out-of-fold result all pointing the same way.

### CNN tuning (Stage 11)

The CNN had been trained with one fixed configuration, while the LSTM and RF were tuned. Six
alternatives, each changing one setting, were trained on the 5 cross-validation folds (seed 42)
and ranked by mean held-out macro F1. The test set was not used. The baseline's fold scores are the
Stage 9 runs; retraining it on one fold reproduced the stored score exactly. Results:
[`artifacts/tuning/cnn_cv_s42.json`](artifacts/tuning/cnn_cv_s42.json).

| Candidate | Mean held-out macro F1 | Folds better than baseline |
|---|---|---|
| **baseline** (kernel 5, channels 64/128/128, dropout 0.3, lr 1e-3, weight decay 1e-4) | **0.9420** | - |
| kernel size 9 | 0.9413 | 2 of 5 |
| weight decay 1e-3 | 0.9408 | 0 of 5 |
| learning rate 5e-4 | 0.9396 | 0 of 5 |
| kernel size 7 | 0.9388 | 1 of 5 |
| last conv layer 256 channels | 0.9381 | 1 of 5 |
| dropout 0.5 | 0.9378 | 1 of 5 |

No candidate beat the baseline, so the CNN configuration is unchanged and no runs had to be redone.
The seven configurations are within 0.0042 of each other, while each one's score moves by 0.11 to
0.13 between folds: within this neighbourhood, the CNN's result depends on the data far more than on
these settings.

Fold 4 shows the same effect directly. All seven configurations score exactly 0.9745 there, because
their only errors are the same 38 of subject 28's 72 sitting windows, predicted as standing. The
Random Forest makes the same 38 errors on that subject. These windows look like standing to every
model tried, so this fold's score is capped by the data, not by the model.

### Nested cross-validation (Stage 12)

In Stage 9 each fold's held-out subjects were also used for early stopping and the RF grid
search, so the CV scores contain some selection optimism. Nested CV removes it. The outer folds are
the Stage 9 folds, and each outer fold is scored once and used for nothing else. Inside, the next
fold is the inner validation set. Every candidate in the model's search space is trained on the
remaining folds: the RF's 4-point grid, the CNN's 7 Stage 11 configurations, and the LSTM's
untuned setting plus the 4 Stage 6b alternatives. The candidate with the best inner-validation
macro F1 is chosen, then refit on all outer-training subjects for the epoch count chosen in the inner
run. Seed 42 throughout. Results:
[`artifacts/results/nested_cv_summary.csv`](artifacts/results/nested_cv_summary.csv),
per fold [`artifacts/results/nested_cv_folds.csv`](artifacts/results/nested_cv_folds.csv).

| Model | Nested: fold macro F1 (mean ± std) | Nested: pooled out-of-fold | Plain CV (Stage 9): pooled out-of-fold | Nested: test macro F1 (5 fold models) | Plain CV: test macro F1 |
|---|---|---|---|---|---|
| Random Forest | 0.8995 ± 0.0451 | 0.8969 | 0.9136 | 0.9068 ± 0.0192 | 0.9138 |
| **1D CNN** | **0.9298 ± 0.0584** | **0.9285** | **0.9419** | **0.9315 ± 0.0145** | **0.9327** |
| LSTM | 0.9050 ± 0.0586 | 0.9053 | 0.9348 | 0.9062 ± 0.0164 | 0.9006 |

- **The CNN is still first.** It beats the RF on 4 of 5 outer folds (the RF again wins only
  fold 1), and on the test set the CNN fold model beats the RF fold model in all 5 pairs. Its
  test score barely moves with nesting (0.932 vs 0.933).
- **Every CV score drops, and the LSTM's drops most.** Pooled out-of-fold macro F1 falls by 0.013
  for the CNN, 0.017 for the RF and 0.030 for the LSTM. The LSTM's 0.935 in Stage 9 was largely
  selection optimism: nested, it is level with the RF (0.905 vs 0.897), which matches its test
  score. This explains most of the CV-test gap noted in Stage 9.
- **Test scores agree with the nested estimates.** For all three models the nested out-of-fold
  score is within 0.01 of the test score, whereas plain CV overstated the LSTM by 0.034.
- **The inner loop rarely picks the same configuration twice.** Over 5 folds each model chose
  4 different configurations: no RF grid point won more than twice, and neither did any CNN or
  LSTM candidate. This fits Stage 11: the
  candidates are so close that the choice between them is mostly noise. On CNN outer fold 3, six
  candidates tied on inner validation because of subject 28's sitting windows (see Stage 11).

Nesting does not change the ranking (CNN, then RF and LSTM close together), but it gives
CV estimates that are free of selection bias and that match the test set.

## Limitations

- **No single decisive test.** On the fixed split, 10 seeds leave the CNN-RF difference borderline
  (p = 0.056), and cross-validation uses 5 folds with one seed each. The CNN's lead over the RF
  rests on several results agreeing rather than on one significant test. Seeds also vary only
  initialisation and batch order on the same split, so they cannot capture the larger effect of
  which subjects are held out.
- **Model selection uses a single held-out group.** Early stopping and the RF grid search use
  4-5 subjects per run, and cross-validation showed that the choice of those subjects shifts scores
  by as much as the choice of model does. Nested cross-validation (Stage 12) removes the resulting
  optimism from the estimates, but each inner loop still selects on one group of 4-5 subjects.
- **The test set is 9 people.** Per-subject accuracy shows that individual subjects move the
  result, so the ranking may not carry over to a different population.
- **Tuning was small and not identical across models.** The RF had a 4-point grid per run, the LSTM
  a 4-candidate search on the fixed validation split (one seed), and the CNN a 6-candidate search
  on the cross-validation folds. Each search changed one setting at a time around a starting
  point, so larger changes (architecture, input features, data augmentation) were not explored.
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
python scripts/tune_cnn.py        # optional, after run_cv.py: CNN search on the CV folds -> artifacts/tuning/
python scripts/run_seeds.py       # rf, cnn, lstm x seeds 42-51 (resumable; skips runs already in the DB)
python scripts/compare_models.py  # mean ± std table -> artifacts/results/multiseed_{runs,summary}.csv
python scripts/make_figures.py    # figures -> artifacts/figures/
python scripts/run_cv.py          # rf, cnn, lstm x 5 subject folds, seed 42 (resumable)
python scripts/compare_cv.py      # CV tables -> artifacts/results/cv_{runs,summary}.csv + cv_folds.png
python scripts/run_nested_cv.py   # nested CV, all three models (slow; resumable via artifacts/results/nested_cv.json)
python scripts/compare_nested_cv.py   # nested CV tables -> artifacts/results/nested_cv_{folds,summary}.csv

python scripts/train.py --model cnn --seed 42   # a single run; add --device cuda/cpu to force a device
```

GitHub Actions runs the test suite on every push to `main` and on pull requests
([`.github/workflows/tests.yml`](.github/workflows/tests.yml)); the test that needs the real
dataset is skipped there. Everything was developed with Python 3.12. `numpy` is pinned below 2.2 to keep earlier results
reproducible.

## Project layout

```
src/har/
  config.py        paths, dataset constants, seeds, model and training configs
  data/            download, loaders, preprocessing, subject-grouped split, pipeline
  db/              SQLAlchemy schema + views, ingestion, repository helpers
  models/          random_forest.py, cnn1d.py, lstm.py
  training/        sklearn and torch runners (training, evaluation, SQL logging)
  evaluation/      metrics, error categories, multi-seed comparison, cross-validation
  viz/             figure data queries and matplotlib figures
scripts/           command-line entry points (see Reproduce)
tests/             76 tests on a synthetic dataset laid out like UCI HAR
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
