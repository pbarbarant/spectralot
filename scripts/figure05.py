# %%
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import ot
import pandas as pd
import seaborn as sns
import submitit
import torch
from conf import IBC_RSVPLANGUAGE_ZMAP_FS5
from fmralign.embeddings.whole_brain import get_laplacian_embedding
from fmralign.methods import OptimalTransport
from fugw.mappings import FUGW
from nilearn.datasets import load_fsaverage
from nilearn.signal import clean
from nilearn.surface import load_surf_data
from scipy.stats import t
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from statannotations.Annotator import Annotator
from statannotations.stats.StatTest import StatTest


def identity_alignment(
    X_train_source, X_train_target, X_test_source, mesh, alpha
):
    return X_test_source


def fugw_alignment(X_train_source, X_train_target, X_test_source, mesh, alpha):
    # Solve with gromov-wasserstein
    X_train_source_torch = torch.from_numpy(X_train_source).to(
        "cuda", dtype=torch.float32
    )
    X_train_target_torch = torch.from_numpy(X_train_target).to(
        "cuda", dtype=torch.float32
    )
    # Normalize X_train_source_torch and X_train_target_torch
    F = ot.dist(X_train_source_torch.T, X_train_target_torch.T)
    (_, norm) = ot.utils.cost_normalization(F, "max", return_value=True)

    X_train_source_torch = X_train_source_torch / torch.sqrt(norm)
    X_train_target_torch = X_train_target_torch / torch.sqrt(norm)

    coords = torch.from_numpy(mesh.coordinates).to("cuda")
    C1 = ot.dist(coords)
    C1 = ot.utils.cost_normalization(C1, "max")

    P_gw = (
        FUGW(alpha=alpha, rho=float("Inf"), eps=1e-4)
        .fit(
            X_train_source_torch,
            X_train_target_torch,
            source_geometry=C1,
            target_geometry=C1,
            solver="sinkhorn",
            solver_params={
                "nits_bcd": 5,
                "nits_uot": 1000,
            },
            verbose=False,
            device="cuda",
        )
        .pi.cpu()
        .numpy()
    )

    return X_test_source @ P_gw * mesh.n_vertices


def spectral_alignment(
    X_train_source, X_train_target, X_test_source, mesh, alpha
):

    evecs = clean(get_laplacian_embedding(mesh, k=3).T).T
    algo = OptimalTransport(reg=1e-3, max_iter=1000, evecs=evecs, alpha=alpha)
    algo.fit(X_train_source, X_train_target)
    return algo.transform(X_test_source)


def get_mesh(hemi):
    mesh = load_fsaverage()["pial"]
    return mesh.parts["right"] if hemi == "lh" else mesh.parts["right"]


@dataclass
class Fold:
    index: int
    target_subject: str
    dict_alignment: dict[str, tuple[np.ndarray, np.ndarray]]
    dict_decoding: dict[str, tuple[np.ndarray, np.ndarray]]
    dict_y: dict[str, np.ndarray]
    dict_aligned: dict[str, np.ndarray] | None = None
    time: float | None = None


SUBJECTS = [
    "sub-01",
    "sub-02",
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
DATA_PREFIX = Path(IBC_RSVPLANGUAGE_ZMAP_FS5)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "ibc_decoding"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def align(fold, method):
    dict_aligned = {}
    X_target_lh_alignment, X_target_rh_alignment = fold.dict_alignment[
        fold.target_subject
    ]
    for sub in SUBJECTS:
        X_source_lh_alignment, X_source_rh_alignment = fold.dict_alignment[sub]
        X_source_lh_decoding, X_source_rh_decoding = fold.dict_decoding[sub]

        X_aligned_lh = method(
            X_source_lh_alignment,
            X_target_lh_alignment,
            X_source_lh_decoding,
            get_mesh("lh"),
            alpha=0.5,
        )
        X_aligned_rh = method(
            X_source_rh_alignment,
            X_target_rh_alignment,
            X_source_rh_decoding,
            get_mesh("rh"),
            alpha=0.5,
        )
        dict_aligned[sub] = np.concatenate([X_aligned_lh, X_aligned_rh], axis=1)
    fold.dict_aligned = dict_aligned


def score_aligned(fold):
    X_train = np.concatenate(
        [
            fold.dict_aligned[sub]
            for sub in SUBJECTS
            if sub != fold.target_subject
        ]
    )
    y_train = np.concatenate(
        [fold.dict_y[sub] for sub in SUBJECTS if sub != fold.target_subject]
    )
    X_test = np.concatenate(fold.dict_decoding[fold.target_subject], axis=1)
    y_test = fold.dict_y[fold.target_subject]

    classifier = LinearSVC(max_iter=100)

    classifier.fit(X_train, y_train)
    score = classifier.score(X_test, y_test)
    return score


def load_subject_data(subject):
    X_lh = load_surf_data(DATA_PREFIX / f"{subject}_hemi-L.gii")
    X_rh = load_surf_data(DATA_PREFIX / f"{subject}_hemi-R.gii")
    labels = pd.read_csv(
        DATA_PREFIX / f"{subject}_labels.csv", header=None
    ).values.flatten()
    runs = pd.read_csv(
        DATA_PREFIX / f"{subject}_runs.csv", header=None
    ).values.flatten()
    return {
        "left_data": X_lh,
        "right_data": X_rh,
        "labels": labels,
        "runs": runs,
    }


def run_decoding_experiment(target_subject):
    rows = []
    for method_name, method in [
        ("identity", identity_alignment),
        ("spectral", spectral_alignment),
        ("fugw", fugw_alignment),
    ]:
        # Load data for source and target subjects
        dict_subject_data = {sub: load_subject_data(sub) for sub in SUBJECTS}
        labels = dict_subject_data[target_subject]["labels"]
        runs = dict_subject_data[target_subject]["runs"]

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
        folds_indices = list(skf.split(runs, runs))

        scores = []
        for fold_idx, (decoding_idx, alignment_idx) in enumerate(folds_indices):
            dict_alignment = {
                sub: (
                    dict_subject_data[sub]["left_data"][alignment_idx],
                    dict_subject_data[sub]["right_data"][alignment_idx],
                )
                for sub in SUBJECTS
            }
            dict_decoding = {
                sub: (
                    dict_subject_data[sub]["left_data"][decoding_idx],
                    dict_subject_data[sub]["right_data"][decoding_idx],
                )
                for sub in SUBJECTS
            }
            dict_y = dict.fromkeys(SUBJECTS, labels[decoding_idx])
            fold = Fold(
                index=fold_idx,
                target_subject=target_subject,
                dict_alignment=dict_alignment,
                dict_decoding=dict_decoding,
                dict_y=dict_y,
            )
            align(fold, method)
            score = score_aligned(fold)
            scores.append(score)

            print(
                f"Method: {method_name}, Fold: {fold_idx + 1}/{len(folds_indices)}, Target Subject: {target_subject}, Score: {score:.4f}"
            )
            rows.append(
                {
                    "target": target_subject,
                    "method": method_name,
                    "score": score,
                    "fold": fold.index,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(
        OUTPUT_DIR / f"{target_subject}.csv",
        index=False,
    )


executor = submitit.AutoExecutor(folder=OUTPUT_DIR.parent.parent / "logs")
executor.update_parameters(
    slurm_time="09:59:00",
    slurm_partition="gpu-best",
    nodes=1,
    slurm_gres="gpu:1",
)
jobs = executor.map_array(run_decoding_experiment, SUBJECTS)
# Block until all jobs complete
results = [job.result() for job in jobs]


############# FIGURE #############
def corrected_dependent_ttest(data1, data2):
    """Adapted from https://gist.github.com/jensdebruijn/13e8eeda85eb8644ac2a4ac4c3b8e732"""
    n = len(data1)
    differences = np.array(data1) - np.array(data2)
    sd = np.std(differences)
    divisor = 1 / n * sum(differences)
    test_training_ratio = 1 / n
    denominator = np.sqrt(1 / n + test_training_ratio) * sd
    t_stat = divisor / denominator
    df = n - 1
    # calculate the p-value
    p = (1.0 - t.cdf(abs(t_stat), df)) * 2.0
    # return everything
    return t_stat, p


class CorrectedDependentTTest(StatTest):
    def __init__(self):
        super().__init__(
            func=corrected_dependent_ttest,
            test_long_name="Corrected Dependent t-test",
            test_short_name="Corrected t-test",
            stat_name="t",
            alpha=0.05,
        )


paths = sorted(OUTPUT_DIR.glob("*.csv"))

# Load all CSV files into a single DataFrame
df = []
for path in paths:
    df.append(pd.read_csv(path))

df = pd.concat(df, ignore_index=True)
# Aggregate scores across the 3 folds for each method and subject
df = df.groupby(["method", "target"], as_index=False)["score"].mean()

# Rename methods
df["method"] = df["method"].replace(
    {
        "identity": "Anatomical",
        "promises": "ProMises",
        "spectral": "SpectralOT",
        "fugw": "FUGW",
    }
)
df.sort_values(by="method", inplace=True)


sns.set_theme(
    context="paper",
    style="ticks",
    rc={
        "figure.figsize": [5, 4],
        "text.usetex": False,
        "font.family": "sans-serif",
        "savefig.dpi": 300,
    },
)

methods_order = ["Anatomical", "ProMises", "SpectralOT", "FUGW"]
colors = sns.color_palette("muted", 4)
palette = {m: colors[i] for i, m in enumerate(methods_order)}

unique_methods = df["method"].unique()

fig, ax = plt.subplots(figsize=(4, 3))

for target in df["target"].unique():
    target_data = (
        df[df["target"] == target]
        .set_index("method")
        .reindex(unique_methods)
        .reset_index()
    )
    ax.plot(
        range(len(unique_methods)),
        target_data["score"].values,
        color="gray",
        alpha=0.4,
        linewidth=0.8,
        zorder=1,
    )

# Add mean bars
sns.boxplot(
    data=df,
    x="method",
    y="score",
    showmeans=True,
    # dodge=True,
    palette=palette,
    meanline=True,
    meanprops={"color": "k", "ls": "-", "lw": 1},
    width=0.2,
    medianprops={"visible": False},
    whiskerprops={"visible": False},
    zorder=10,
    showfliers=False,
    showbox=False,
    showcaps=False,
    linewidth=0.3,
    fill=False,
    ax=ax,
    legend=False,
)
# Strip plot on top
sns.stripplot(
    data=df,
    x="method",
    y="score",
    order=unique_methods,
    palette=palette,
    jitter=False,
    size=4,
    zorder=2,
    ax=ax,
)


# Significance annotations
pairs = [
    ("Anatomical", "FUGW"),
    ("Anatomical", "SpectralOT"),
    ("FUGW", "SpectralOT"),
]
annotator = Annotator(ax, pairs, data=df, x="method", y="score")
annotator.configure(
    test=CorrectedDependentTTest(),
    text_format="star",
    loc="outside",
    line_width=0.8,
    text_offset=1,
    fontsize=10,
)
annotator.apply_and_annotate()

# Axes labels and style
ax.set_xlabel("")
ax.set_ylabel("Accuracy →", fontweight="bold", fontsize=10)
ax.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
ax.set_axisbelow(True)
ax.tick_params(axis="x", rotation=0, labelsize=10)
plt.ylim(0.1, 0.5)

# Add hline for chance level
chance_level = 1 / 6
ax.axhline(
    y=chance_level,
    color="gray",
    alpha=0.6,
    linestyle="--",
    linewidth=2,
    zorder=0,
)

sns.despine()
plt.tight_layout()

# Save the figure
fig.savefig(OUTPUT_DIR.parent / "figure05.pdf", dpi=300)
