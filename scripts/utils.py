import matplotlib.pyplot as plt
import numpy as np
import ot
import torch
from fmralign.embeddings.whole_brain import get_laplacian_embedding
from fmralign.methods import OptimalTransport
from fugw.mappings import FUGW
from nilearn.datasets import load_fsaverage
from nilearn.plotting.cm import mix_colormaps
from nilearn.plotting.surface._matplotlib_backend import (
    _compute_facecolors,
    _get_view_plot_surf,
)
from nilearn.signal import clean
from nilearn.surface import load_surf_mesh


def _plot_surf(
    surf_mesh,
    axes,
    figure,
    surf_map=None,
    bg_map=None,
    hemi="left",
    view=None,
    avg_method=None,
    alpha=None,
    title=None,
):
    """
    Adapted from 'nilearn/plotting/surface/_matplotlib_backend.py'

    Implement 'matplotlib' backend code for
    `~nilearn.plotting.surface.surf_plotting.plot_surf` function.

    Parameters
    ----------
    surf_map : 2D array (n_vertices, 4): RGBA colors per vertex (values 0-1)
    """
    # adjust non-common params
    if avg_method is None:
        avg_method = "mean"
    if alpha is None:
        alpha = "auto"

    coords, faces = load_surf_mesh(surf_mesh)

    # Center the mesh
    coords -= np.mean(coords, axis=0)
    limits = [coords.min(), coords.max()]

    # Get elevation and azimut from view
    elev, azim = _get_view_plot_surf(hemi, view)

    axes.set_xlim(*limits)
    axes.set_ylim(*limits)
    axes.view_init(elev=elev, azim=azim)
    axes.set_axis_off()

    # plot mesh without data
    p3dcollec = axes.plot_trisurf(
        coords[:, 0],
        coords[:, 1],
        coords[:, 2],
        triangles=faces,
        linewidth=0.1,
        antialiased=False,
        color="white",
    )

    # reduce viewing distance to remove space around mesh
    axes.set_box_aspect(None, zoom=1.3)

    # Compute background face colors
    bg_face_colors = _compute_facecolors(bg_map, faces, coords.shape[0], alpha)

    if surf_map is not None:
        # Check if surf_map contains RGB(A) colors
        surf_map = np.asarray(surf_map)

        # RGB or RGBA colors provided per vertex
        # Average vertex colors to get face colors
        face_colors = np.mean(surf_map[faces], axis=1)

        # Clip values to valid range [0, 1]
        face_colors = np.clip(face_colors, 0, 1)

        # Mix with background colors
        face_colors = mix_colormaps(face_colors, bg_face_colors)

        p3dcollec.set_facecolors(face_colors)
        p3dcollec.set_edgecolors(face_colors)
    else:
        # No surf_map, use background colors
        p3dcollec.set_facecolors(bg_face_colors)
        p3dcollec.set_edgecolors(bg_face_colors)

    if title is not None:
        axes.set_title(title)

    return figure


def compute_rgba(data, alpha=0.7):
    """Compute face colors for the destrieux atlas with given alpha.\n
    Use the 'prism' colormap"""
    normalized_data = (data - data.min()) / (data.max() - data.min())
    surf_map = plt.get_cmap("prism")(normalized_data)
    surf_map[:, 3] = alpha
    return surf_map


def get_gradient(coords, values):
    X = np.column_stack(
        [coords[:, 0], coords[:, 1], coords[:, 2], np.ones(len(coords))]
    )
    coef, _, _, _ = np.linalg.lstsq(X, values, rcond=None)

    # Global gradient vector
    global_gradient = coef[:3]
    direction = global_gradient / np.linalg.norm(global_gradient)

    return direction


def get_matching_bases(mesh1, mesh2, k=3):
    geom1 = get_laplacian_embedding(mesh1, k=k)
    geom2 = get_laplacian_embedding(mesh2, k=k)
    for i in range(k):
        # Get the gradient of the i-th eigenvector
        gradient1 = get_gradient(mesh1.coordinates, geom1[i, :].ravel())
        gradient2 = get_gradient(mesh2.coordinates, geom2[i, :].ravel())
        if np.dot(gradient1, gradient2) < 0:
            geom1[i, :] *= -1

    return clean(geom1.T).T, clean(geom2.T).T


def get_entropy(P):
    P_normalized = P / P.sum(axis=0, keepdims=True)
    return -(P_normalized * np.log(P_normalized + 1e-12)).sum(axis=0)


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
                "nits_bcd": 10,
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


def promises_alignment(
    X_train_source, X_train_target, X_test_source, mesh, alpha
):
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
    C = ot.dist(coords)
    C = ot.utils.cost_normalization(C, "max")
    F = torch.exp(-C)

    Uy, sy, Vy = torch.linalg.svd(X_train_target_torch, full_matrices=False)
    Ux, sx, Vx = torch.linalg.svd(X_train_source_torch, full_matrices=False)
    A = (1 - alpha) * torch.diag(sy) @ Uy.T @ Ux @ torch.diag(sx) + alpha * (
        Vy @ F @ Vx.T
    )
    U, s, V = torch.linalg.svd(A)
    R = Vy.T @ U @ V @ Vx

    X_test_source_torch = torch.from_numpy(X_test_source).to(
        "cuda", dtype=torch.float32
    )
    return (X_test_source_torch @ R).cpu().numpy()


def get_mesh(hemi):
    mesh = load_fsaverage()["pial"]
    return mesh.parts["right"] if hemi == "lh" else mesh.parts["right"]
