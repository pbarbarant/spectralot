# Author: Pierre-Louis Barbarant (Inria)
# %%
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from conf import THINGS_GLMSINGLE
from nilearn.datasets import load_fsaverage
from nilearn.surface import load_surf_data
from sklearn.svm import LinearSVC
from utils import (
    fugw_alignment,
    get_mesh,
    identity_alignment,
    promises_alignment,
    spectral_alignment,
)


def load_neuromod_labels(
    prefix: Path,
    subject: str,
):
    y_stim = np.load(
        (
            f"{prefix}/{subject}/descriptive/"
            f"{subject}_task-things_desc-perImage_labels.npy"
        ),
        allow_pickle=True,
    ).astype(str)
    json_path = f"{prefix}/task-things_imgAnnotations.json"
    with open(json_path, "r") as f:
        cat_dict = json.load(f)
    mask = [
        False if cat_dict.get(sv)["highercat27_names"] == "nan" else True
        for sv in y_stim
    ]

    y_cat = []
    for sv in y_stim:
        y_cat.append(cat_dict.get(sv)["highercat27_names"])

    return y_stim[mask], np.array(y_cat, dtype=str)[mask], mask


def load_subject_data(subject: str, prefix: Path):
    subject_dir = prefix / subject / "descriptive"
    y_stim, y_cat, mask = load_neuromod_labels(prefix, subject)
    X = np.concatenate(
        [
            load_surf_data(
                subject_dir
                / f"{subject}_task-things_space-fsaverage5_stat-betas_desc-perImage_statseries_side-lh.gii"
            ).astype(np.float32),
            load_surf_data(
                subject_dir
                / f"{subject}_task-things_space-fsaverage5_stat-betas_desc-perImage_statseries_side-rh.gii"
            ).astype(np.float32),
        ],
    ).T
    X_ = X[mask]
    return X_, y_stim, y_cat


def split_alignment_dataset(
    X_source,
    y_stim_source,
    y_cat_source,
    X_target,
    y_stim_target,
    y_cat_target,
):
    df = pd.DataFrame(
        {
            "stimuli": np.concatenate([y_stim_source, y_stim_target]),
            "category": np.concatenate([y_cat_source, y_cat_target]),
            "is_source": [True] * len(y_stim_source)
            + [False] * len(y_stim_target),
            "subject_idx": np.concatenate(
                [
                    np.arange(len(y_stim_source)),
                    np.arange(len(y_stim_target)),
                ]
            ),
        }
    )

    # stimuli that appear in both source and target
    shared_stims = df.groupby("stimuli")["is_source"].nunique().eq(2)

    df_shared = df[df["stimuli"].isin(shared_stims[shared_stims].index)]

    # choose one shared stimulus per category for alignment
    align_stims = (
        df_shared.sort_values("stimuli").groupby("category")["stimuli"].first()
    )

    df["set"] = np.where(
        df["stimuli"].isin(align_stims),
        "alignment",
        "decoding",
    )

    # split back into source / target
    src = df[df["is_source"]]
    tgt = df[~df["is_source"]]

    X_alignment_source = X_source[src["set"].eq("alignment").values]
    y_alignment_source = y_stim_source[src["set"].eq("alignment").values]

    X_alignment_target = X_target[tgt["set"].eq("alignment").values]
    y_alignment_target = y_stim_target[tgt["set"].eq("alignment").values]

    # Check equality between source and target alignment stimuli
    assert np.array_equal(y_alignment_source, y_alignment_target), (
        "Alignment stimuli do not match between source and target."
    )

    X_decoding_source = X_source[src["set"].eq("decoding").values]
    y_decoding_source = y_cat_source[src["set"].eq("decoding").values]

    X_decoding_target = X_target[tgt["set"].eq("decoding").values]
    y_decoding_target = y_cat_target[tgt["set"].eq("decoding").values]

    return (
        X_alignment_source,
        X_alignment_target,
        X_decoding_source,
        y_decoding_source,
        X_decoding_target,
        y_decoding_target,
    )


def load_and_split_data(source_subject, target_subject, prefix):
    X_source, y_stim_source, y_cat_source = load_subject_data(
        source_subject,
        prefix,
    )
    X_target, y_stim_target, y_cat_target = load_subject_data(
        target_subject,
        prefix,
    )
    return split_alignment_dataset(
        X_source,
        y_stim_source,
        y_cat_source,
        X_target,
        y_stim_target,
        y_cat_target,
    )


PREFIX = Path(THINGS_GLMSINGLE)
polymesh = load_fsaverage()["pial"]

rows = []
for source_subject, target_subject in permutations(
    ["sub-01", "sub-02", "sub-03"], 2
):
    (
        X_alignment_source,
        X_alignment_target,
        X_decoding_source,
        y_decoding_source,
        X_decoding_target,
        y_decoding_target,
    ) = load_and_split_data(source_subject, target_subject, PREFIX)

    for method_name, method in [
        ("identity", identity_alignment),
        ("spectral", spectral_alignment),
        ("promises", promises_alignment),
        ("fugw", fugw_alignment),
    ]:
        X_aligned_left = method(
            X_alignment_source[:, :10242],
            X_alignment_target[:, :10242],
            X_decoding_source[:, :10242],
            get_mesh("lh"),
            alpha=0.5,
        )
        X_aligned_right = method(
            X_alignment_source[:, 10242:],
            X_alignment_target[:, 10242:],
            X_decoding_source[:, 10242:],
            get_mesh("rh"),
            alpha=0.5,
        )
        aligned_source = np.concatenate(
            [X_aligned_left, X_aligned_right], axis=1
        )
        print(
            f"{method_name} alignment completed for {source_subject} -> {target_subject}"
        )
        classifier = LinearSVC(max_iter=100)
        classifier.fit(X_decoding_target, y_decoding_target)
        score = classifier.score(aligned_source, y_decoding_source)
        rows.append(
            {
                "source": source_subject,
                "target": target_subject,
                "method": method_name,
                "score": score,
            }
        )

df_results = pd.DataFrame(rows)

# Create subject pair column
df_results["pair"] = (
    df_results["source"] + " $\\rightarrow$ " + df_results["target"]
)

# Pivot the table: rows = pairs, columns = methods
df_pivot = df_results.pivot(index="pair", columns="method", values="score")
latex_output = df_pivot.to_latex(
    float_format="%.3f",
    caption="Decoding accuracy by alignment method",
    label="tab:decoding",
)
# Save the LaTeX table to a file
output_path = Path(__file__).resolve().parent.parent / "outputs"
with open(
    str(output_path / "table1.tex"),
    "w",
) as f:
    f.write(latex_output)
