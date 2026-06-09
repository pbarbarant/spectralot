# %%
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from conf import IBC_DERIVATIVES
from ibc_public import utils_data
from matplotlib.patches import Patch
from nilearn.surface import load_surf_data
from scipy.stats import pearsonr
from utils import (
    fugw_alignment,
    get_mesh,
    identity_alignment,
    promises_alignment,
    spectral_alignment,
)


def load_from_gii(paths):
    contrasts = []
    for p in paths:
        data = load_surf_data(p)
        contrasts.append(data)
    return np.vstack(contrasts)


def load_training_data(df, sub, hemi):
    training_contrasts = [
        "ArchiStandard",
        "ArchiSpatial",
        "ArchiSocial",
        "ArchiEmotional",
    ]
    paths = df.query(
        f"subject == '{sub}' and side == '{hemi}' and task in {training_contrasts}"
    )["path"].values
    return load_from_gii(paths)


def load_test_data(df, sub, hemi):
    test_contrasts = ["MathLanguage"]
    paths = df.query(
        f"subject == '{sub}' and side == '{hemi}' and task in {test_contrasts}"
    )["path"].values
    return load_from_gii(paths)


def align_and_score(
    X_train_source,
    X_train_target,
    X_test_source,
    X_test_target,
    mesh,
    alpha,
    alignment_callback,
):
    X_aligned = alignment_callback(
        X_train_source, X_train_target, X_test_source, mesh, alpha
    )
    scores = [
        pearsonr(X_aligned[i, :], X_test_target[i, :]).statistic
        for i in range(X_aligned.shape[0])
    ]
    return scores


db = utils_data.make_surf_db(
    derivatives=IBC_DERIVATIVES,
    mesh="fsaverage5",
    subject_list=["sub-04", "sub-09"],
    task_list=[
        "ArchiStandard",
        "ArchiSpatial",
        "ArchiSocial",
        "ArchiEmotional",
        "MathLanguage",
    ],
)


# %%
rows = []
for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
    time_identity = 0.0
    time_spectral = 0.0
    time_promises = 0.0
    time_fugw = 0.0
    scores_identity = {}
    scores_spectral = {}
    scores_promises = {}
    scores_fugw = {}
    for hemi in ["lh", "rh"]:
        print(f"Processing hemisphere {hemi} with alpha={alpha}")
        X_train_source = load_training_data(db, "sub-04", hemi)
        X_train_target = load_training_data(db, "sub-09", hemi)
        X_test_source = load_test_data(db, "sub-04", hemi)
        X_test_target = load_test_data(db, "sub-09", hemi)
        mesh = get_mesh(hemi)

        scores_identity[hemi] = align_and_score(
            X_train_source,
            X_train_target,
            X_test_source,
            X_test_target,
            mesh,
            alpha,
            identity_alignment,
        )

        start = time.time()
        scores_spectral[hemi] = align_and_score(
            X_train_source,
            X_train_target,
            X_test_source,
            X_test_target,
            mesh,
            alpha,
            spectral_alignment,
        )
        time_spectral += time.time() - start

        start = time.time()
        scores_promises[hemi] = align_and_score(
            X_train_source,
            X_train_target,
            X_test_source,
            X_test_target,
            mesh,
            alpha,
            promises_alignment,
        )
        time_promises += time.time() - start

        start = time.time()
        scores_fugw[hemi] = align_and_score(
            X_train_source,
            X_train_target,
            X_test_source,
            X_test_target,
            mesh,
            alpha,
            fugw_alignment,
        )
        time_fugw += time.time() - start

    scores_identity_averaged = np.mean(
        [scores_identity[hemi] for hemi in ["lh", "rh"]], axis=0
    )
    scores_spectral_averaged = np.mean(
        [scores_spectral[hemi] for hemi in ["lh", "rh"]], axis=0
    )
    scores_promises_averaged = np.mean(
        [scores_promises[hemi] for hemi in ["lh", "rh"]], axis=0
    )
    scores_fugw_averaged = np.mean(
        [scores_fugw[hemi] for hemi in ["lh", "rh"]], axis=0
    )

    for score in scores_identity_averaged:
        rows.append(
            {
                "method": "Anatomical",
                "alpha": alpha,
                "pearson": score,
                "time": time_identity,
            }
        )
    for score in scores_spectral_averaged:
        rows.append(
            {
                "method": "Spectral OT",
                "alpha": alpha,
                "pearson": score,
                "time": time_spectral,
            }
        )
    for score in scores_promises_averaged:
        rows.append(
            {
                "method": "ProMises",
                "alpha": alpha,
                "pearson": score,
                "time": time_promises,
            }
        )
    for score in scores_fugw_averaged:
        rows.append(
            {
                "method": "FUGW",
                "alpha": alpha,
                "pearson": score,
                "time": time_fugw,
            }
        )

output_path = Path(__file__).resolve().parent.parent / "outputs"
df = pd.DataFrame(rows)

############# FIGURE #############
sns.set_theme(
    context="paper",
    style="ticks",
    rc={
        "figure.figsize": [7, 3],
        "text.usetex": False,
        "font.family": "sans-serif",
        "savefig.dpi": 300,
    },
)

output_path = Path(__file__).resolve().parent.parent / "outputs"


plot_df = df.copy()

# Create combined x-axis label for non-Anatomical methods
plot_df["x_label"] = plot_df.apply(
    lambda row: (
        "Anatomical"
        if row["method"] == "Anatomical"
        else f"α={row['alpha']:.2f}"
    ),
    axis=1,
)

fig, axes = plt.subplots(1, 2)

methods = ["Anatomical", "ProMises", "Spectral OT", "FUGW"]
colors = sns.color_palette("muted", 4)
palette = {m: colors[i] for i, m in enumerate(methods)}

# Left plot
ax1 = axes[0]

sns.pointplot(
    data=plot_df,
    x="x_label",
    y="pearson",
    hue="method",
    hue_order=methods,
    palette=palette,
    marker="D",
    linestyles="-.",
    dodge=False,
    errorbar="sd",
    capsize=0.1,
    markersize=4,
    linewidth=1.5,
    err_kws={"linewidth": 1.5, "alpha": 0.7},
    ax=ax1,
)

# Add anatomical baseline
anatomical_median = plot_df[plot_df["method"] == "Anatomical"][
    "pearson"
].median()
ax1.axhline(
    y=anatomical_median,
    color=palette["Anatomical"],
    alpha=0.4,
    linestyle="--",
    linewidth=2,
    zorder=1,
)

ax1.set_xlabel("")
ax1.tick_params(axis="x", rotation=30, labelsize=10)
plt.setp(ax1.get_xticklabels(), ha="right")
ax1.set_ylabel("Pearson Correlation →", fontweight="bold", fontsize=10)
ax1.set_title(
    "A.",
    fontweight="bold",
    fontsize=13,
    loc="left",
)

ax1.text(
    0.59,
    -0.45,
    "← More Functional          More Anatomical →",
    transform=ax1.transAxes,
    ha="center",
    va="bottom",
    fontsize=6,
)
ax1.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
ax1.set_axisbelow(True)
ax1.legend_.remove()

# Right plot
ax2 = axes[1]
time_df = df.copy()
time_df = time_df[time_df["method"] != "Anatomical"]

sns.barplot(
    data=time_df.sort_values("method"),
    x="method",
    y="time",
    palette=palette,
    alpha=0.7,
    edgecolor="black",
    linewidth=1,
    ax=ax2,
    errorbar="sd",
)

# Add value labels
for i, row in time_df.groupby("method")["time"].mean().reset_index().iterrows():
    ax2.text(
        i,
        row["time"] * 1.3,
        f"{row['time']:.2f}s",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=10,
    )

ax2.set_xlabel("")
ax2.set_ylabel("Computation Time (s) ←", fontweight="bold", fontsize=10)
ax2.tick_params(axis="x", rotation=30, labelsize=10)
plt.setp(ax2.get_xticklabels(), ha="right")
ax2.set_title("B.", fontweight="bold", fontsize=13, loc="left")
ax2.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
ax2.set_axisbelow(True)
ax2.set_yscale("log")
ax2.set_ylim(0.1, time_df["time"].max() * 2)

sns.despine()

# Legend
legend_elements = [
    Patch(facecolor=palette[m], alpha=0.7, label=m) for m in methods
]
fig.legend(
    handles=legend_elements,
    loc="lower center",
    ncol=4,
    frameon=True,
    edgecolor="black",
    fontsize=11,
    bbox_to_anchor=(0.5, 0),
)

plt.tight_layout()
plt.show()

fig.savefig(
    output_path / "figure04.pdf",
    bbox_inches="tight",
    dpi=300,
)
