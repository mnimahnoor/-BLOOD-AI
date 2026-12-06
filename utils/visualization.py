
"""
utils/visualization.py - Matplotlib charts (dark navy/teal style) and small HTML helpers for the UI.

Charts only plot values that are passed in from config.py (recorded results) or from live inference.
If data is missing (for example no training history file), the chart says so instead of inventing curves.
"""
import html
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

NAVY = "#0a1628"
PANEL = "#11213a"
TEAL = "#14b8a6"
TEAL_LIGHT = "#5eead4"
AMBER = "#f59e0b"
RED = "#f87171"
GRID = "#27405f"
TEXT = "#dbeafe"


def _fig(w=6.4, h=3.8, ncols=1):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h))
    fig.patch.set_facecolor(PANEL)
    axes_list = np.atleast_1d(axes)

    for ax in axes_list:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=9)

        for s in ax.spines.values():
            s.set_color(GRID)

        ax.title.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.xaxis.label.set_color(TEXT)
        ax.grid(axis="y", color=GRID, alpha=0.5, linewidth=0.7)
        ax.set_axisbelow(True)

    return fig, axes if ncols > 1 else axes_list[0]


def _label_bars(ax, bars, fmt="{:.2f}", pad=1.0):
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + pad,
            fmt.format(b.get_height()),
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=8
        )


def _message_fig(text: str):
    fig, ax = _fig(6.4, 3.0)
    ax.axis("off")
    ax.text(
        0.5, 0.5, text,
        ha="center",
        va="center",
        color=TEXT,
        fontsize=10,
        wrap=True
    )
    return fig


# ----------------------------------------------------------------------------
# Recorded-result charts
# ----------------------------------------------------------------------------

def classification_comparison_fig():
    r1 = config.STAGE1_RESULTS["MobileNetV2"]
    r2 = config.STAGE1_RESULTS["YOLOv8n-cls"]

    fig, (a, b) = _fig(9.5, 3.8, 2)

    bars = a.bar(
        ["MobileNetV2\n(test acc.)", "YOLOv8n-cls\n(top-1)", "YOLOv8n-cls\n(top-5)"],
        [
            r1["Test accuracy"],
            r2["Top-1 accuracy"],
            r2["Top-5 accuracy"]
        ],
        color=[AMBER, TEAL, TEAL_LIGHT]
    )

    a.set_ylim(0, 112)
    a.set_ylabel("%")
    a.set_title("Stage 1: accuracy")
    _label_bars(a, bars)

    macro = {
        k: v for k, v in r1.items()
        if k.startswith("Macro")
    }

    bars = b.bar(
        [k.replace("Macro ", "") for k in macro],
        list(macro.values()),
        color=AMBER
    )

    b.set_ylim(0, 112)
    b.set_title("MobileNetV2 macro metrics")
    _label_bars(b, bars)

    fig.tight_layout()
    return fig


def detection_validation_fig():
    v = config.STAGE2_VALIDATION

    fig, ax = _fig()

    bars = ax.bar(
        list(v),
        list(v.values()),
        color=TEAL
    )

    ax.set_ylim(0, 112)
    ax.set_ylabel("%")
    ax.set_title("Stage 2: best VALIDATION metrics")

    _label_bars(ax, bars)

    fig.tight_layout()
    return fig


def detection_final_eval_fig():
    e = config.STAGE2_FINAL_EVAL

    fig, (a, b) = _fig(9.5, 3.8, 2)

    bars = a.bar(
        ["TP", "FP", "FN"],
        [e["TP"], e["FP"], e["FN"]],
        color=[TEAL, RED, AMBER]
    )

    a.set_title("Stage 2: final evaluation counts")
    _label_bars(a, bars, "{:.0f}", pad=15)

    keys = [
        "Micro precision",
        "Micro recall",
        "Micro F1"
    ]

    bars = b.bar(
        ["Precision", "Recall", "F1"],
        [e[k] for k in keys],
        color=TEAL_LIGHT
    )

    b.set_ylim(0, 112)
    b.set_ylabel("%")
    b.set_title("Final evaluation (micro-averaged)")

    _label_bars(b, bars)

    fig.tight_layout()
    return fig


def detection_counting_fig():
    """
    Displays per-class test counts only when verified data is available.
    Does not invent or substitute missing counting values.
    """

    d = config.STAGE2_TEST_COUNTING

    classes = d.get("Class", [])
    actual = d.get("Actual", [])
    predicted = d.get("Predicted", [])

    # Check whether all three lists contain matching data.
    if not classes or not actual or not predicted:
        return _message_fig(
            "Per-class test counting data is not available yet.\n\n"
            "The counting report has not been verified, so values "
            "are not displayed or invented."
        )

    if not (len(classes) == len(actual) == len(predicted)):
        return _message_fig(
            "Per-class test counting data is incomplete.\n\n"
            "The class, actual and predicted lists must have "
            "matching lengths."
        )

    if len(classes) != 3:
        return _message_fig(
            "Per-class test counting chart requires verified data "
            "for all three classes: WBC, RBC and Platelets."
        )

    try:
        actual = [float(v) for v in actual]
        predicted = [float(v) for v in predicted]
    except (TypeError, ValueError):
        return _message_fig(
            "Counting data contains invalid values and cannot "
            "be plotted."
        )

    if not all(np.isfinite(v) for v in actual + predicted):
        return _message_fig(
            "Counting data contains non-finite values and cannot "
            "be plotted."
        )

    x = np.arange(len(classes))

    fig, ax = _fig()

    b1 = ax.bar(
        x - 0.2,
        actual,
        0.4,
        label="Actual",
        color=GRID
    )

    b2 = ax.bar(
        x + 0.2,
        predicted,
        0.4,
        label="Predicted",
        color=TEAL
    )

    ax.set_xticks(x)
    ax.set_xticklabels(classes)

    # Log scale is useful for counts with large differences.
    # Use linear scale if any value is zero or negative.
    if all(v > 0 for v in actual + predicted):
        ax.set_yscale("log")

    ax.set_title("Stage 2: test counting")
    ax.legend(
        facecolor=PANEL,
        edgecolor=GRID,
        labelcolor=TEXT
    )

    for bars in (b1, b2):
        for bar in bars:
            height = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{int(height)}",
                ha="center",
                va="bottom",
                color=TEXT,
                fontsize=8
            )

    fig.tight_layout()
    return fig


def segmentation_metrics_fig():
    m = config.STAGE3_TEST

    fig, ax = _fig(7.2, 3.8)

    bars = ax.bar(
        list(m),
        [v * 100 for v in m.values()],
        color=TEAL
    )

    ax.set_ylim(80, 101)
    ax.set_ylabel("%")
    ax.set_title("Stage 3: U-Net TEST metrics (y-axis starts at 80%)")

    _label_bars(ax, bars, pad=0.2)

    plt.setp(
        ax.get_xticklabels(),
        rotation=15
    )

    fig.tight_layout()
    return fig


def load_training_history() -> Optional[pd.DataFrame]:
    """Reads models/stage3/training_history.csv if it exists."""

    path = config.UNET_TRAINING_HISTORY_CSV

    if not path.is_file():
        return None

    try:
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]

        need = {
            "epoch",
            "train_loss",
            "val_loss"
        }

        return df if need.issubset(df.columns) else None

    except Exception:
        return None


def loss_curve_fig():
    df = load_training_history()

    if df is None:
        return _message_fig(
            "Training history not available.\n"
            "Place a CSV with columns epoch, train_loss, val_loss at\n"
            "models/stage3/training_history.csv to display the real loss curves.\n"
            "(Only the best validation loss, 0.0636 at epoch 29, "
            "was recorded in the project notes.)"
        )

    fig, ax = _fig(7.2, 3.8)

    ax.plot(
        df["epoch"],
        df["train_loss"],
        color=TEAL,
        label="Train loss",
        linewidth=2
    )

    ax.plot(
        df["epoch"],
        df["val_loss"],
        color=AMBER,
        label="Validation loss",
        linewidth=2
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Stage 3: U-Net training / validation loss")

    ax.legend(
        facecolor=PANEL,
        edgecolor=GRID,
        labelcolor=TEXT
    )

    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Live-result chart
# ----------------------------------------------------------------------------

def probability_fig(results: List[Tuple[str, List[Tuple[str, float]]]]):
    n = max(1, len(results))

    fig, axes = _fig(5.2 * n, 3.6, n)
    axes = np.atleast_1d(axes)

    for ax, (model_name, top) in zip(axes, results):
        names = [t[0] for t in top][::-1]
        probs = [t[1] * 100 for t in top][::-1]

        colors = [
            TEAL if i == len(probs) - 1 else GRID
            for i in range(len(probs))
        ]

        bars = ax.barh(
            names,
            probs,
            color=colors
        )

        ax.set_xlim(0, 112)
        ax.set_xlabel("Probability (%)")
        ax.set_title(f"{model_name}: top-{len(top)}")
        ax.grid(axis="x", color=GRID, alpha=0.5)
        ax.grid(axis="y", visible=False)

        for b, p in zip(bars, probs):
            ax.text(
                p + 1,
                b.get_y() + b.get_height() / 2,
                f"{p:.2f}%",
                va="center",
                color=TEXT,
                fontsize=8
            )

    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# HTML helpers
# ----------------------------------------------------------------------------

def esc(text) -> str:
    return html.escape(str(text))


def metric_card(label: str, value: str, sub: str = "") -> str:
    sub_html = (
        f'<div class="mc-sub">{esc(sub)}</div>'
        if sub else ""
    )

    return (
        f'<div class="metric-card">'
        f'<div class="mc-label">{esc(label)}</div>'
        f'<div class="mc-value">{esc(value)}</div>'
        f'{sub_html}</div>'
    )


def card_row(cards: List[str]) -> str:
    return (
        '<div class="card-row">'
        + "".join(cards)
        + "</div>"
    )


def notice(text: str, kind: str = "warn") -> str:
    """kind: 'warn' (amber), 'info' (teal), 'error' (red)."""

    return f'<div class="notice notice-{kind}">{text}</div>'


def status_table_html(statuses) -> str:
    rows = []

    for s in statuses:
        badge = (
            '<span class="badge badge-ok">AVAILABLE</span>'
            if s.available
            else '<span class="badge badge-miss">MISSING</span>'
        )

        rows.append(
            f"<tr><td>{esc(s.label)}</td>"
            f"<td>{badge}</td>"
            f"<td>{esc(s.detail)}</td></tr>"
        )

    return (
        '<table class="status-table">'
        '<thead><tr><th>Model</th><th>Status</th>'
        '<th>Details</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>"
    )


def workflow_html() -> str:
    steps = [
        ("Input image", "Blood smear"),
        ("Classification", "YOLOv8n-cls: WBC type classification"),
        ("Detection", "YOLOv8: WBC, RBC, Platelets"),
        ("Segmentation", "U-Net: RBC mask")
    ]

    parts = []

    for i, (title, subtitle) in enumerate(steps):
        parts.append(
            f'<div class="wf-step">'
            f'<div class="wf-title">{esc(title)}</div>'
            f'<div class="wf-sub">{esc(subtitle)}</div>'
            f'</div>'
        )

        if i < len(steps) - 1:
            parts.append(
                '<div class="wf-arrow">&rarr;</div>'
            )

    return (
        '<div class="workflow">'
        + "".join(parts)
        + "</div>"
    )
