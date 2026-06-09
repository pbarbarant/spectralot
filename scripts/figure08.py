# Dependence on the number of eigenmodes
# Author: Pierre-Louis Barbarant (Inria)
# %%
from pathlib import Path

import gdist
import matplotlib.pyplot as plt
import numpy as np
import ot
import seaborn as sns
import torch
from fmralign.embeddings.whole_brain import get_laplacian_embedding
from fmralign.methods import OptimalTransport
from fugw.mappings import FUGW
from nilearn.datasets import (
    fetch_surf_fsaverage,
)
from nilearn.signal import clean
from nilearn.surface import load_surf_mesh

sns.set_theme(
    context="paper",
    style="ticks",
)


def compute_geometry_from_mesh(mesh):
    """Util function to compute matrix of geodesic distances of a mesh."""
    coordinates, triangles = mesh.coordinates, mesh.faces
    geometry = gdist.local_gdist_matrix(
        coordinates.astype(np.float64), triangles.astype(np.int32)
    ).toarray()

    return geometry


def compute_sot_plan(mesh, eps):
    evecs = clean(get_laplacian_embedding(mesh, k=3).T).T
    algo = OptimalTransport(reg=eps, max_iter=1000)
    algo.fit(evecs, evecs)
    return algo.R.cpu().numpy()


def compute_fugw_plan(mesh, eps):
    # Solve with gromov-wasserstein
    n = mesh.n_vertices
    X_train_source_torch = torch.zeros(n).to("cuda", dtype=torch.float32)
    X_train_target_torch = torch.zeros(n).to("cuda", dtype=torch.float32)

    coords = torch.from_numpy(mesh.coordinates).to("cuda")
    C1 = ot.dist(coords)
    C1 = ot.utils.cost_normalization(C1, "max")

    P_gw = (
        FUGW(alpha=1, rho=float("Inf"), eps=eps)
        .fit(
            X_train_source_torch.unsqueeze(1).T,
            X_train_target_torch.unsqueeze(1).T,
            source_geometry=C1,
            target_geometry=C1,
            solver="sinkhorn",
            solver_params={
                "nits_bcd": 10,
                "nits_uot": 1000,
            },
            verbose=False,
            device="cuda",
        )
        .pi.cpu()
        .numpy()
    )

    return P_gw


def vertex_spread(D, P, n_samples=100):
    n, p = P.shape

    row_sums = P.sum(axis=1, keepdims=True)
    P_norm = P / np.where(row_sums > 0, row_sums, 1)

    spread = np.empty(n)

    for i in range(n):
        prob = P_norm[i]
        j_samples = np.random.choice(p, size=n_samples, p=prob)
        k_samples = np.random.choice(p, size=n_samples, p=prob)
        spread[i] = D[j_samples, k_samples].mean()

    return spread


surf_mesh = load_surf_mesh(fetch_surf_fsaverage("fsaverage5")["infl_left"])
bg_map = fetch_surf_fsaverage("fsaverage5")["sulc_left"]
geodesic_matrix = compute_geometry_from_mesh(surf_mesh)


k_values = list(range(1, 11))
mean_geodesic_errors = []
geodesic_errors_per_k = {}

epsilons = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


dict_sot = {}
dict_fugw = {}

for eps in epsilons:
    print(f"Processing epsilon={eps}...")
    P_sot = compute_sot_plan(surf_mesh, eps=eps)
    P_fugw = compute_fugw_plan(surf_mesh, eps=eps)
    spread_sot = vertex_spread(geodesic_matrix, P_sot)
    spread_fugw = vertex_spread(geodesic_matrix, P_fugw)
    dict_sot[eps] = np.mean(spread_sot)
    dict_fugw[eps] = np.mean(spread_fugw)


# %%
sot_spreads = [dict_sot[eps] for eps in epsilons]
fugw_spreads = [dict_fugw[eps] for eps in epsilons]

sns.set_theme(style="whitegrid", font_scale=1.1)
fig, ax = plt.subplots(figsize=(7, 4.5))

methods = ["Anatomical", "ProMises", "Spectral OT", "FUGW"]
colors = sns.color_palette("muted", 4)
palette = {m: colors[i] for i, m in enumerate(methods)}

ax.plot(
    epsilons,
    sot_spreads,
    marker="o",
    linewidth=2,
    label="Spectral OT",
    color=palette["Spectral OT"],
)
ax.plot(
    epsilons,
    fugw_spreads,
    marker="o",
    linewidth=2,
    label="FUGW",
    color=palette["FUGW"],
)


ax.set_xscale("log")
ax.set_xlabel("ε  (log scale)", fontsize=11)
ax.set_ylabel("Mean vertex spread (mm)", fontsize=11)
ax.legend(frameon=True, fontsize=10)

sns.despine()
fig.tight_layout()

output_path = Path(__file__).resolve().parent.parent / "outputs"
fig.savefig(
    output_path / "figure08.pdf",
    dpi=300,
    bbox_inches="tight",
)
