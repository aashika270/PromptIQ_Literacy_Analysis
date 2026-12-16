"""
visualization.py
----------------
Plot helpers that save every figure into 04_Visualizations/.
"""
import os
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

VIS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "04_Visualizations")
PALETTE = {"Low": "#d9534f", "Mid": "#f0ad4e", "High": "#5cb85c"}
sns.set_theme(style="whitegrid", context="notebook")


def save_fig(fig, filename):
    """Save a matplotlib figure to 04_Visualizations/<filename>."""
    os.makedirs(VIS_DIR, exist_ok=True)
    path = os.path.join(VIS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_confusion_matrix(cm, labels, title="Confusion Matrix", normalize=False):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    data = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalize else cm
    sns.heatmap(data, annot=True, fmt=".2f" if normalize else "d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_xlabel("Predicted band"); ax.set_ylabel("Actual band"); ax.set_title(title)
    return fig


def plot_feature_importance(names, values, title="Feature importance", top=15):
    order = np.argsort(values)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(np.array(names)[order], np.array(values)[order], color="#3b7dd8")
    ax.set_title(title); ax.set_xlabel("Importance")
    return fig
