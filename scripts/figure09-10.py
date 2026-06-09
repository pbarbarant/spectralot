# %%
import time
from itertools import combinations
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
    get_mesh,
    identity_alignment,
    promises_alignment,
    spectral_alignment,
)

SUBJECTS = [
    "sub-01",
    "sub-04",
    "sub-05",
    "sub-06",
    "sub-07",
    "sub-08",
    "sub-09",
    "sub-11",
    "sub-12",
    "sub-13",
    "sub-14",
    "sub-15",
]


METHODS = {
    "Anatomical": identity_alignment,
    "ProMises": promises_alignment,
    "Spectral OT": spectral_alignment,
}

HEMIS = ["lh", "rh"]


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


def load_subject_data(db, subject, hemi):
    return {
        "X_train": load_training_data(db, subject, hemi),
        "X_test": load_test_data(db, subject, hemi),
    }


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


def remove_extra_session(df):
    # Find sessions for ArchiSocial
    archi_social = df[df["task"] == "ArchiSocial"].copy()

    # Get subjects with 2 sessions
    sessions_per_subject = (
        archi_social.groupby("subject")["session"].unique().apply(sorted)
    )
    subjects_with_2 = sessions_per_subject[sessions_per_subject.apply(len) == 2]

    # Get the first session to remove for those subjects
    sessions_to_remove = subjects_with_2.apply(lambda x: x[0])

    # Build a mask to drop those rows
    mask = df.apply(
        lambda row: (
            row["task"] == "ArchiSocial"
            and row["subject"] in sessions_to_remove.index
            and row["session"] == sessions_to_remove[row["subject"]]
        ),
        axis=1,
    )

    return df[~mask]


def run_alignment_for_pair(db, source, target, alpha):
    """Run all alignment methods for a single subject pair and alpha."""
    scores = {method: {} for method in METHODS}
    times = {method: 0.0 for method in METHODS}

    for hemi in HEMIS:
        source_data = load_subject_data(db, source, hemi)
        target_data = load_subject_data(db, target, hemi)
        mesh = get_mesh(hemi)

        for method_name, alignment_fn in METHODS.items():
            print(
                f"[{source} -> {target}] hemi={hemi}, alpha={alpha}, method={method_name}"
            )
            start = time.time()
            scores[method_name][hemi] = align_and_score(
                source_data["X_train"],
                target_data["X_train"],
                source_data["X_test"],
                target_data["X_test"],
                mesh,
                alpha,
                alignment_fn,
            )
            times[method_name] += time.time() - start

    return scores, times


def average_scores_across_hemis(scores):
    return {
        method: np.mean([scores[method][hemi] for hemi in HEMIS], axis=0)
        for method in METHODS
    }


def scores_to_rows(averaged_scores, times, source, target, alpha):
    rows = []
    for method, method_scores in averaged_scores.items():
        for score in method_scores:
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "method": method,
                    "alpha": alpha,
                    "pearson": score,
                    "time": times[method],
                }
            )
    return rows


def run_experiment(db, pairs, alphas):
    rows = []

    for source, target in pairs:
        for alpha in alphas:
            scores, times = run_alignment_for_pair(db, source, target, alpha)
            averaged_scores = average_scores_across_hemis(scores)
            rows.extend(
                scores_to_rows(averaged_scores, times, source, target, alpha)
            )

    return pd.DataFrame(rows)


db = utils_data.make_surf_db(
    derivatives=IBC_DERIVATIVES,
    mesh="fsaverage5",
    subject_list=SUBJECTS,
    task_list=[
        "ArchiStandard",
        "ArchiSpatial",
        "ArchiSocial",
        "ArchiEmotional",
        "MathLanguage",
    ],
)
db = remove_extra_session(db)
pairs = combinations(SUBJECTS, 2)
alphas = [0.0, 0.25, 0.5, 0.75, 1.0]

df = run_experiment(db, pairs, alphas)

output_path = Path(__file__).resolve().parent.parent / "outputs"


sns.set_theme(
    context="paper",
    style="ticks",
    rc={
        "text.usetex": False,
        "font.family": "sans-serif",
        "savefig.dpi": 300,
    },
)

# Prepare data for plotting
plot_df = df.copy()

plot_df["alpha"] = plot_df.apply(
    lambda row: (
        "Anatomical"
        if row["method"] == "Anatomical"
        else f"α={row['alpha']:.2f}"
    ),
    axis=1,
)

methods = ["Anatomical", "ProMises", "Spectral OT", "FUGW"]
colors = sns.color_palette("muted", 4)
palette = {m: colors[i] for i, m in enumerate(methods)}
# Remove FUGW from palette
methods = [m for m in methods if m != "FUGW"]

fig, axes = plt.subplots(figsize=(7, 5))
sns.pointplot(
    data=plot_df,
    x="alpha",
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
    ax=axes,
)

# Add anatomical baseline
anatomical_median = plot_df[plot_df["method"] == "Anatomical"][
    "pearson"
].median()
axes.axhline(
    y=anatomical_median,
    color=palette["Anatomical"],
    alpha=0.4,
    linestyle="--",
    linewidth=2,
    zorder=1,
)

axes.set_xlabel("")
axes.tick_params(axis="x", rotation=30, labelsize=10)
plt.setp(axes.get_xticklabels(), ha="right")
axes.set_ylabel("Pearson Correlation →", fontweight="bold", fontsize=10)
axes.text(
    0.59,
    1.05,
    "← More Functional                              More Anatomical →",
    transform=axes.transAxes,
    ha="center",
    va="bottom",
    fontsize=11,
)
axes.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
axes.set_axisbelow(True)
axes.legend_.remove()
plt.tight_layout()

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
    bbox_to_anchor=(0.5, -0.1),
)
sns.despine()
plt.show()

fig.savefig(
    output_path / "figure09.pdf",
    bbox_inches="tight",
)

# %%

# One heatmap per method
methods = df["method"].unique()
pivot = (
    df.groupby(["source", "target", "method"])["pearson"].mean().reset_index()
)

# Compute difference with Anatomical baseline
anatomical = pivot[pivot["method"] == "Anatomical"].set_index(
    ["source", "target"]
)["pearson"]
pivot["pearson_diff"] = pivot.apply(
    lambda row: row["pearson"] - anatomical.loc[(row["source"], row["target"])],
    axis=1,
)

non_anatomical = pivot[pivot["method"] != "Anatomical"]
methods = non_anatomical["method"].unique()
alphas = sorted(df["alpha"].unique())

fig, axes = plt.subplots(
    len(alphas),
    len(methods),
    figsize=(6 * len(methods), 4 * len(alphas)),
    sharey=True,
    sharex=True,
)

# Shared color scale
vmin = non_anatomical["pearson_diff"].min()
vmax = non_anatomical["pearson_diff"].max()
abs_max = max(abs(vmin), abs(vmax))

pivot_alpha = (
    df.groupby(["source", "target", "method", "alpha"])["pearson"]
    .mean()
    .reset_index()
)
anatomical_alpha = pivot_alpha[pivot_alpha["method"] == "Anatomical"].set_index(
    ["source", "target", "alpha"]
)["pearson"]
pivot_alpha["pearson_diff"] = pivot_alpha.apply(
    lambda row: (
        row["pearson"]
        - anatomical_alpha.loc[(row["source"], row["target"], row["alpha"])]
    ),
    axis=1,
)
non_anatomical_alpha = pivot_alpha[pivot_alpha["method"] != "Anatomical"]

for i, alpha in enumerate(alphas):
    for j, method in enumerate(methods):
        ax = axes[i, j]
        subset = non_anatomical_alpha[
            (non_anatomical_alpha["method"] == method)
            & (non_anatomical_alpha["alpha"] == alpha)
        ]
        matrix = subset.pivot(
            index="source", columns="target", values="pearson_diff"
        )
        sns.heatmap(
            matrix,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-abs_max,
            vmax=abs_max,
            cbar=False,
        )
        if i == 0:
            ax.set_title(method, fontweight="bold", fontsize=12)
        if j == 0:
            ax.set_ylabel(r"$\alpha$" + f"={alpha}\nSource", fontsize=12)
        else:
            ax.set_ylabel("")
        ax.set_xlabel("Target" if i == len(alphas) - 1 else "", fontsize=12)

plt.tight_layout(rect=[0, 0.02, 1, 1])

cbar_ax = fig.add_axes([0.25, 0.01, 0.5, 0.01])
norm = plt.Normalize(vmin=-abs_max, vmax=abs_max)
sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
cbar.set_label(
    "Difference in Pearson Correlation vs Anatomical",
    fontsize=15,
    fontweight="bold",
)

plt.show()

fig.savefig(
    output_path / "figure10.pdf",
    bbox_inches="tight",
)
