# Author: Pierre-Louis Barbarant (Inria)
# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import ot
import pandas as pd
import seaborn as sns
import torch
from fmralign.methods import OptimalTransport
from fugw.mappings import FUGW
from matplotlib import cm
from matplotlib.colors import Normalize
from neuromaps.datasets import fetch_fslr
from nilearn import plotting
from nilearn.datasets import (
    fetch_atlas_surf_destrieux,
    fetch_surf_fsaverage,
)
from nilearn.surface import load_surf_data, load_surf_mesh
from statannotations.Annotator import Annotator
from utils import (
    _plot_surf,
    compute_rgba,
    get_entropy,
    get_matching_bases,
)

sns.set_theme(
    context="paper",
    style="ticks",
)


def plot_entropy_comparison(
    ax,
    entropy_gw,
    entropy_spectral,
):
    methods = ["Anatomical", "ProMises", "Spectral", "GW"]
    colors = sns.color_palette("muted", 4)
    palette = {m: colors[i] for i, m in enumerate(methods)}
    df = pd.DataFrame(
        {
            "Entropy": np.concatenate([entropy_gw, entropy_spectral]),
            "Method": ["GW"] * len(entropy_gw)
            + ["Spectral"] * len(entropy_spectral),
        }
    )

    sns.violinplot(
        x="Method",
        y="Entropy",
        palette=palette,
        data=df,
        inner="box",
        ax=ax,
        alpha=0.75,
        linecolor="k",
        width=0.4,
    )
    sns.despine(ax=ax)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(True)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("left")
    ax.set_xlabel(None)
    ax.set_ylabel("Vertex Entropy ←")

    # Add grid
    ax.yaxis.grid(True, alpha=0.25, linestyle="--", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Add pvalue
    pairs = [("GW", "Spectral")]
    annotator = Annotator(ax, pairs, data=df, x="Method", y="Entropy")
    annotator.configure(
        test="t-test_ind", text_format="star", loc="outside", verbose=0
    )
    annotator.apply_and_annotate()


if __name__ == "__main__":
    fsaverage5 = load_surf_mesh(
        fetch_surf_fsaverage("fsaverage5")["infl_right"]
    )
    fsaverage_sulc = fetch_surf_fsaverage("fsaverage5")["sulc_right"]
    fslr = load_surf_mesh(fetch_fslr("8k")["inflated"].R)
    fslr_sulc = -load_surf_data(fetch_fslr("8k")["sulc"].R)

    atlas = fetch_atlas_surf_destrieux()
    surf_map = compute_rgba(atlas.map_left, alpha=0.7)

    geom_fsaverage, geom_fslr = get_matching_bases(fsaverage5, fslr, k=3)
    nits_uot = 1000
    reg = 1e-4

    # %%
    # Solve with gromov-wasserstein
    coords_fsaverage = torch.from_numpy(fsaverage5.coordinates).to("cuda")
    coords_fslr = torch.from_numpy(fslr.coordinates).to("cuda")
    C1 = ot.dist(coords_fsaverage)
    C2 = ot.dist(coords_fslr)

    C1 = C1 / C1.max()
    C2 = C2 / C2.max()

    P_gw = (
        FUGW(alpha=1, rho=float("Inf"), eps=reg)
        .fit(
            torch.zeros(fsaverage5.n_vertices, device="cuda").unsqueeze(1).T,
            torch.zeros(fslr.n_vertices, device="cuda").unsqueeze(1).T,
            source_geometry=C1,
            target_geometry=C2,
            solver="sinkhorn",
            solver_params={
                "nits_bcd": 10,
                "nits_uot": nits_uot,
            },
            verbose=True,
            device="cuda",
        )
        .pi.cpu()
        .numpy()
    )

    aligned_surf_map_gw = (surf_map[:, :3].T @ P_gw * fsaverage5.n_vertices).T
    aligned_surf_map_gw = np.hstack(
        [aligned_surf_map_gw, 0.7 * np.ones(fslr.n_vertices).reshape(-1, 1)]
    )

    # %% Spectral OT
    algo = OptimalTransport(reg=reg, max_iter=nits_uot, verbose=1)
    algo.fit(geom_fsaverage, geom_fslr)

    aligned_surf_map = algo.transform(surf_map[:, :3].T).T
    aligned_surf_map = np.hstack(
        [aligned_surf_map, 0.7 * np.ones(fslr.n_vertices).reshape(-1, 1)]
    )

    # %%
    entropy_gw = get_entropy(P_gw)
    entropy_spectral = get_entropy(algo.R.cpu().numpy())
    fig = plt.figure(figsize=plt.figaspect(0.5))
    ax = fig.add_subplot(2, 4, 1, projection="3d")
    ax.set_title(
        "A.",
        fontweight="bold",
        fontsize=13,
        loc="left",
        y=1.1,
    )
    _plot_surf(
        surf_mesh=fsaverage5,
        bg_map=fsaverage_sulc,
        hemi="right",
        view="lateral",
        title=f"Source fsverage5\nNumb. vertices={fsaverage5.n_vertices}",
        axes=ax,
        figure=fig,
    )
    ax = fig.add_subplot(2, 4, 5, projection="3d")
    _plot_surf(
        surf_mesh=fslr,
        bg_map=fslr_sulc,
        hemi="right",
        view="lateral",
        title=f"Target fs_LR8k\nNumb. vertices={fslr.n_vertices}",
        axes=ax,
        figure=fig,
    )
    ax = fig.add_subplot(2, 4, 3, projection="3d")
    _plot_surf(
        surf_mesh=fslr,
        surf_map=aligned_surf_map_gw,
        bg_map=fslr_sulc,
        hemi="right",
        view="lateral",
        title="Gromov-Wasserstein\n(Thual 2022.)",
        axes=ax,
        figure=fig,
    )
    ax = fig.add_subplot(2, 4, 4, projection="3d")
    _plot_surf(
        surf_mesh=fslr,
        surf_map=aligned_surf_map,
        bg_map=fslr_sulc,
        hemi="right",
        view="lateral",
        title="Spectral OT\n(Ours)",
        axes=ax,
        figure=fig,
    )
    ax = fig.add_subplot(2, 4, 2, projection="3d")
    ax.set_title(
        "B.",
        fontweight="bold",
        fontsize=13,
        loc="left",
        y=1.1,
    )
    _plot_surf(
        surf_mesh=fsaverage5,
        surf_map=surf_map,
        bg_map=fsaverage_sulc,
        hemi="right",
        view="lateral",
        title="Destrieux Atlas",
        axes=ax,
        figure=fig,
    )
    ax = fig.add_subplot(2, 4, 6)
    ax.set_title("C.", fontweight="bold", fontsize=13, loc="left")
    plot_entropy_comparison(ax, entropy_gw, entropy_spectral)
    ax = fig.add_subplot(2, 4, 7, projection="3d")
    plotting.plot_surf_stat_map(
        surf_mesh=fslr,
        stat_map=entropy_gw,
        bg_map=fslr_sulc,
        hemi="right",
        title="Gromov-Wasserstein\n(Thual 2022.)",
        axes=ax,
        vmax=5,
        cmap="OrRd",
        colorbar=False,
    )
    ax = fig.add_subplot(2, 4, 8, projection="3d")
    plotting.plot_surf_stat_map(
        surf_mesh=fslr,
        stat_map=entropy_spectral,
        bg_map=fslr_sulc,
        hemi="right",
        title="Spectral OT\n(Ours)",
        axes=ax,
        vmax=5,
        cmap="OrRd",
        colorbar=False,
    )

    # Add colorbar
    norm = Normalize(vmin=0, vmax=5)  # Adjust vmin, vmax to your data range
    sm = cm.ScalarMappable(cmap="OrRd", norm=norm)
    sm.set_array([])
    pos = ax.get_position()
    cbar_ax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.01, pos.height])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Vertex Entropy ←")

    ax_top_left = fig.axes[1]
    ax_top_right = fig.axes[3]
    ax_bottom_left = fig.axes[5]
    x_sep = fig.axes[1].get_position().x1

    fig.lines.append(
        plt.Line2D(
            [x_sep, x_sep],
            [0, 1],
            transform=fig.transFigure,
            color="k",
            linewidth=1.2,
            alpha=1.0,
        )
    )

    y_sep = ax_bottom_left.get_position().y1

    fig.lines.append(
        plt.Line2D(
            [ax_top_left.get_position().x1, pos.x1 + 0.02],
            [y_sep + 0.1, y_sep + 0.1],
            transform=fig.transFigure,
            color="k",
            linewidth=1.2,
            alpha=1.0,
        )
    )

    fig.show()
    output_path = Path(__file__).resolve().parent.parent / "outputs"
    output_path.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path / "figure06.png", dpi=300, bbox_inches="tight")
