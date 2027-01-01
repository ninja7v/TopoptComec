# topoptcomec/core/stress.py
# MIT License - Copyright (c) 2025-2027 Luc Prevost
# Von Mises stress of a finished design.

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from topoptcomec.core.grid import StructuredGrid

# Type aliases
FloatArray = npt.NDArray[np.float64]

#: Elements below this total density are not considered material: no stress.
MATERIAL_THRESHOLD = 0.5
#: Exponent of the density in the stress (see :func:`von_mises_stress`).
STRESS_EXPONENT = 0.5


def _displacement_gradients(u: FloatArray, grid: StructuredGrid) -> FloatArray:
    """Displacement gradients ``du_i/dX_j`` at the element centers.

    Shape ``(nel, dim, dim)``. The vertical displacement points opposite to
    the grid rows, hence the sign of the y derivatives.
    """
    dim = grid.ndim
    nodal = u.reshape((max(grid.nelz, 0) + 1, grid.nelx + 1, grid.nely + 1, dim))
    # Array axes of x, y and z, and the direction of each coordinate.
    axes = {0: (1, 1.0), 1: (2, -1.0), 2: (0, 1.0)}
    gradients = np.empty((grid.nel, dim, dim))
    for j in range(dim):
        axis, sign = axes[j]
        derivative = sign * np.diff(nodal, axis=axis)
        for other in range(dim):
            if other != j:  # average over the nodes of the element
                a = axes[other][0]
                n = derivative.shape[a]
                derivative = 0.5 * (
                    derivative.take(range(n - 1), axis=a)
                    + derivative.take(range(1, n), axis=a)
                )
        gradients[:, :, j] = derivative.reshape(-1, dim)
    return gradients


def von_mises_stress(
    u: FloatArray,
    xPhys: FloatArray,
    Dimensions: dict,
    Materials: dict,
    Optimizer: dict,
) -> FloatArray:
    """
    Compute the von Mises stress at the center of every element.

    The strain and the material law are those of the solver that produced
    ``u``: small strains, or Green-Lagrange strains for the non-linear analysis
    (the stress is then the second Piola-Kirchhoff one, which ignores rigid
    rotations and equals the usual stress while the strains stay small). 2D
    designs are in plane stress.

    The stiffness of intermediate densities is artificial, so is their stress.
    The usual relaxation of stress-based topology optimization is applied:

    .. math::

        \\boldsymbol\\sigma_e =
        \\sum_m \\rho_{e,m}^{1/2}\\,\\mathbf{D}_m\\,\\boldsymbol\\varepsilon_e

    It is exact in solid elements and vanishes with the density.

    Parameters
    ----------
    u : FloatArray
        Displacement vector returned by the solver, shape (ndof,).
    xPhys : FloatArray
        Element densities, shape (nel,) or (n_mat, nel).
    Dimensions, Materials, Optimizer : dict
        Preset sections the result was computed with.

    Returns
    -------
    FloatArray
        Stresses in the unit of ``E``, shape (nel,); NaN outside the material.
    """
    nelx, nely, nelz = (int(v) for v in Dimensions["nelxyz"])
    grid = StructuredGrid(nelx, nely, max(0, nelz))
    H = _displacement_gradients(np.asarray(u, dtype=np.float64), grid)
    strain = 0.5 * (H + H.transpose(0, 2, 1))
    if Optimizer.get("analysis") == "Nonlinear":
        strain += 0.5 * H.transpose(0, 2, 1) @ H
    trace = np.trace(strain, axis1=1, axis2=2)[:, None, None]

    densities = np.atleast_2d(xPhys)
    stress = np.zeros_like(strain)
    for rho, E, nu in zip(densities, Materials["E"], Materials["nu"]):
        lam = nu / (1 - nu**2) if nelz <= 0 else nu / ((1 + nu) * (1 - 2 * nu))
        factor = E * np.clip(rho, 0.0, 1.0) ** STRESS_EXPONENT
        stress += factor[:, None, None] * (
            strain / (1 + nu) + lam * trace * np.eye(grid.ndim)
        )

    # Valid in plane stress too, where the out-of-plane stress is zero.
    mean = np.trace(stress, axis1=1, axis2=2) / 3.0
    squared = 1.5 * (np.einsum("eij,eij->e", stress, stress) - 3.0 * mean**2)
    von_mises = np.sqrt(np.maximum(squared, 0.0))
    von_mises[densities.sum(axis=0) <= MATERIAL_THRESHOLD] = np.nan
    return von_mises
