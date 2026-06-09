# Dependence on the number of eigenmodes
# Author: Pierre-Louis Barbarant (Inria)
# %%

from pathlib import Path

import gdist
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from fmralign.embeddings.whole_brain import get_laplacian_embedding
from fmralign.methods import OptimalTransport
from nilearn.datasets import (
    fetch_surf_fsaverage,
)
from nilearn.plotting import plot_surf_stat_map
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


def compute_transport_plan(mesh, k=3):
    evecs = clean(get_laplacian_embedding(mesh, k=k).T).T
    algo = OptimalTransport(reg=1e-4, max_iter=1000)
    algo.fit(evecs, evecs)
    return algo.R.cpu().numpy()


def geodesic_error(D, P):
    """Compute the geodesic error of a transport plan P given a geodesic matrix D."""
    return (P * D).sum(axis=0) / P.sum(axis=0)


surf_mesh = load_surf_mesh(fetch_surf_fsaverage("fsaverage5")["infl_left"])
bg_map = fetch_surf_fsaverage("fsaverage5")["sulc_left"]
geodesic_matrix = compute_geometry_from_mesh(surf_mesh)


k_values = list(range(1, 11))
mean_geodesic_errors = []
geodesic_errors_per_k = {}

mesh_surface_keys = [1, 2, 3, 5, 10]

for k in k_values:
    print(f"Computing transport plan for k={k}...")
    P = compute_transport_plan(surf_mesh, k=k)
    geo_errors = geodesic_error(geodesic_matrix, P)
    mean_geodesic_errors.append(geo_errors.mean())
    if k in mesh_surface_keys:
        geodesic_errors_per_k[k] = geo_errors


n_mesh = len(mesh_surface_keys)
vmax = max(geodesic_errors_per_k[k].max() for k in mesh_surface_keys)

# %%
fig = plt.figure(figsize=(n_mesh + 5, 2.5))
gs = fig.add_gridspec(
    2,
    1 + n_mesh,
    width_ratios=[1.4] + [1] * n_mesh,
    height_ratios=[1, 0.06],
    wspace=0.05,
    hspace=0.15,
)

ax_line = fig.add_subplot(gs[:, 0])
sns.lineplot(
    x=k_values,
    y=mean_geodesic_errors,
    ax=ax_line,
    marker="o",
    color=sns.color_palette("deep")[0],
    linewidth=2,
    markersize=7,
)
# Mark the 5 k values shown on meshes with vertical dashed lines
for k in mesh_surface_keys:
    ax_line.axvline(k, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

ax_line.set_xlabel("Number of eigenmodes (k)")
ax_line.set_ylabel("Mean geodesic error (mm)")
ax_line.set_title(
    "A.                             B.",
    fontweight="bold",
    fontsize=11,
    loc="left",
    y=1.1,
)
ax_line.set_xticks(k_values)
sns.despine(ax=ax_line)

for col_idx, k in enumerate(mesh_surface_keys):
    ax_3d = fig.add_subplot(gs[0, col_idx + 1], projection="3d")
    plot_surf_stat_map(
        surf_mesh=surf_mesh,
        stat_map=geodesic_errors_per_k[k],
        bg_map=bg_map,
        bg_on_data=True,
        hemi="left",
        view="lateral",
        colorbar=False,
        vmax=vmax,
        cmap="OrRd",
        title=f"k={k}",
        axes=ax_3d,
        figure=fig,
    )

cbar_ax = fig.add_subplot(gs[1, 1:])
sm = plt.cm.ScalarMappable(cmap="OrRd", norm=plt.Normalize(vmin=0, vmax=vmax))
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
cbar.set_label("Geodesic error (mm)")

output_path = Path(__file__).resolve().parent.parent / "outputs"
fig.savefig(
    output_path / "figure07.pdf",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
