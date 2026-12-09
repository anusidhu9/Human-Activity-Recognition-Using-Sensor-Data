"""Stage 8 figures (matplotlib, static PNG for the README).

Colour roles: one fixed hue per model (identity, never re-ordered), a single blue
ramp for magnitudes (confusion matrices). Text stays in neutral inks; model
identity is always also given by a legend or a direct label, never colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from har.evaluation.compare import MODEL_NAMES, MODEL_ORDER  # noqa: E402

MODEL_COLORS = {"rf": "#257de0", "cnn": "#f47230", "lstm": "#00b894"}
SHORT_ACTIVITY = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Laying"]

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2, "legend.frameon": False, "legend.labelcolor": INK,
}


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _seed_label(seeds) -> str:
    """'seeds 42-51' for a contiguous range, else the list."""
    s = sorted({int(x) for x in seeds})
    if len(s) == 1:
        return f"seed {s[0]}"
    return f"seeds {s[0]}-{s[-1]}" if s == list(range(s[0], s[-1] + 1)) else         "seeds " + ", ".join(map(str, s))


def _n_runs(df: pd.DataFrame) -> int:
    """Runs per model (the same for every model in these figures)."""
    return int(df.groupby("model_type")["experiment_id"].nunique().max())


def _models(df: pd.DataFrame) -> list[str]:
    return [m for m in MODEL_ORDER if m in set(df["model_type"])]


# ------------------------------------------------------------------------ figures
def model_comparison(runs: pd.DataFrame, path: Path,
                     title: str = "Macro F1 per seed: validation vs test") -> Path:
    """Validation vs test macro-F1: one dot per seed, a bar for the mean (shared y-scale)."""
    models = _models(runs)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
        for ax, col, panel in zip(axes, ["val_macro_f1", "test_macro_f1"],
                                  ["Validation (4 held-out train subjects)",
                                   "Test (9 unseen subjects)"]):
            for i, m in enumerate(models):
                v = runs.loc[runs["model_type"] == m, col].to_numpy()
                ax.hlines(v.mean(), i - 0.28, i + 0.28, color=MODEL_COLORS[m], lw=2)
                ax.scatter(np.full(len(v), i) + np.linspace(-0.08, 0.08, len(v)), v, s=36,
                           color=MODEL_COLORS[m], edgecolor="white", linewidth=1.5, zorder=3)
                ax.annotate(f"{v.mean():.3f}", (i + 0.3, v.mean()), va="center",
                            fontsize=9, color=INK)
            ax.set_xticks(range(len(models)), [MODEL_NAMES[m] for m in models])
            ax.set_xlim(-0.5, len(models) - 0.2)
            ax.grid(axis="x", visible=False)
            ax.set_title(panel)
        axes[0].set_ylabel(f"Macro F1 (dots = {_seed_label(runs['seed'])}, line = mean)")
        fig.suptitle(title,
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        fig.tight_layout()
        return _save(fig, path)


def confusion_matrices(cms: dict[str, np.ndarray], path: Path, n_runs: int = 1) -> Path:
    """Row-normalised test confusion matrices, counts pooled over seeds."""
    models = [m for m in MODEL_ORDER if m in cms]
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.6))
        axes = np.atleast_1d(axes)
        for ax, m in zip(axes, models):
            cm = cms[m]
            pct = cm / cm.sum(axis=1, keepdims=True) * 100
            im = ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
            for t in range(pct.shape[0]):
                for p in range(pct.shape[1]):
                    if cm[t, p] == 0:
                        continue
                    ax.text(p, t, f"{pct[t, p]:.0f}" if pct[t, p] >= 1 else "<1",
                            ha="center", va="center", fontsize=8.5,
                            color="white" if pct[t, p] > 55 else INK)
            ax.set_xticks(range(6), SHORT_ACTIVITY, rotation=45, ha="right")
            ax.set_yticks(range(6), SHORT_ACTIVITY if ax is axes[0] else [])
            ax.tick_params(length=0)
            ax.set_xlabel("Predicted")
            for s in ax.spines.values():
                s.set_visible(False)
            errors = int(cm.sum() - np.trace(cm))
            ax.set_title(f"{MODEL_NAMES[m]}  ·  {errors} errors over {n_runs} seeds")
        axes[0].set_ylabel("True activity")
        cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.02)
        cbar.set_label("% of true class", color=INK_2)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(colors=INK_2)
        fig.suptitle("Test confusion (row %): sitting vs standing is the shared weak spot",
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        return _save(fig, path)


def per_class_f1(df: pd.DataFrame, path: Path) -> Path:
    """Per-activity test F1: mean over seeds (dot) and seed range (line)."""
    models = _models(df)
    offsets = np.linspace(-0.22, 0.22, len(models))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4))
        for off, m in zip(offsets, models):
            g = df[df["model_type"] == m].groupby("activity_id")["value"]
            x = np.arange(6) + off
            ax.vlines(x, g.min(), g.max(), color=MODEL_COLORS[m], lw=2)
            ax.scatter(x, g.mean(), s=40, color=MODEL_COLORS[m], edgecolor="white",
                       linewidth=1.5, zorder=3, label=MODEL_NAMES[m])
        ax.set_xticks(range(6), SHORT_ACTIVITY)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(f"Test F1 (dot = mean, line = range over {_n_runs(df)} seeds)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(models))
        ax.set_title("Per-activity test F1: sitting and standing are hardest for every model")
        fig.tight_layout()
        return _save(fig, path)


def training_curves(hist: pd.DataFrame, path: Path) -> Path:
    """Validation macro-F1 per epoch for each torch run; the kept epoch is marked."""
    models = [m for m in MODEL_ORDER if m in set(hist["model_type"])]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, m in zip(axes, models):
            h = hist[hist["model_type"] == m]
            for seed, g in h.groupby("seed"):
                ax.plot(g["epoch"], g["val_macro_f1"], color=MODEL_COLORS[m], lw=1.6, alpha=0.9)
                best = g.loc[g["val_macro_f1"].idxmax()]
                ax.scatter(best["epoch"], best["val_macro_f1"], s=40, color=MODEL_COLORS[m],
                           edgecolor="white", linewidth=1.5, zorder=3)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(f"{MODEL_NAMES[m]}  ·  one line per seed ({_seed_label(h['seed'])})")
            ax.set_xlabel("Epoch")
        axes[0].set_ylabel("Validation macro F1")
        fig.suptitle("Early stopping: dot = epoch kept (best validation macro F1), "
                     "training stops 10 epochs later",
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        fig.tight_layout()
        return _save(fig, path)


def per_subject_accuracy(df: pd.DataFrame, path: Path) -> Path:
    """Test accuracy per unseen subject, mean over seeds, one dot per model."""
    models = _models(df)
    subjects = sorted(df["subject_id"].unique())
    offsets = np.linspace(-0.2, 0.2, len(models))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 3.8))
        for off, m in zip(offsets, models):
            g = df[df["model_type"] == m].groupby("subject_id")["accuracy"].mean()
            ax.scatter(np.arange(len(subjects)) + off, g.reindex(subjects), s=40,
                       color=MODEL_COLORS[m], edgecolor="white", linewidth=1.5, zorder=3,
                       label=MODEL_NAMES[m])
        ax.set_xticks(range(len(subjects)), [str(s) for s in subjects])
        ax.set_xlabel("Test subject id")
        ax.set_ylabel(f"Accuracy (mean of {_n_runs(df)} seeds)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(models))
        ax.set_title("Per-subject test accuracy: subjects differ far more than models do")
        fig.tight_layout()
        return _save(fig, path)


def cv_folds(runs: pd.DataFrame, path: Path) -> Path:
    """Stage 9: macro F1 per CV fold, on the fold's held-out subjects and on the test set."""
    models = _models(runs)
    folds = sorted(runs["fold"].unique())
    labels = [f"fold {k}\n" + runs.loc[runs["fold"] == k, "val_subjects"].iloc[0]
              .replace(",", " ") for k in folds]
    offsets = np.linspace(-0.2, 0.2, len(models))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
        for ax, col, title in zip(axes, ["val_macro_f1", "test_macro_f1"],
                                  ["Held-out training subjects of the fold",
                                   "Test set (same 9 subjects for every fold)"]):
            for off, m in zip(offsets, models):
                g = runs[runs["model_type"] == m].set_index("fold")[col].reindex(folds)
                ax.scatter(np.arange(len(folds)) + off, g, s=40, color=MODEL_COLORS[m],
                           edgecolor="white", linewidth=1.5, zorder=3, label=MODEL_NAMES[m])
            ax.set_xticks(range(len(folds)), labels, fontsize=8)
            ax.grid(axis="x", visible=False)
            ax.set_title(title)
        axes[0].set_ylabel("Macro F1 (seed 42)")
        fig.suptitle("Subject cross-validation: the CNN beats the RF on 4 of 5 folds; "
                     "the LSTM is strong in CV but weak on test",
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", ncol=len(models))
        return _save(fig, path)
