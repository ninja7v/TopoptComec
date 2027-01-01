# tests/test_stress.py
# MIT License - Copyright (c) 2025-2027 Luc Prevost
# Tests for the von Mises stress.

import numpy as np
import pytest

from topoptcomec import exporters
from topoptcomec.core.grid import StructuredGrid
from topoptcomec.core.nonlinear import NonlinearFEM
from topoptcomec.core.stress import von_mises_stress

MATERIALS = {"E": [2.0], "nu": [0.3]}


def _nodes(grid: StructuredGrid) -> np.ndarray:
    """Node coordinates with y pointing up, in the flat node order."""
    z, x, y = np.meshgrid(
        np.arange(max(grid.nelz, 0) + 1.0),
        np.arange(grid.nelx + 1.0),
        -np.arange(grid.nely + 1.0),
        indexing="ij",
    )
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()])[:, : grid.ndim]


def _stress(u, grid, analysis="Linear", xPhys=None, materials=MATERIALS):
    dimensions = {"nelxyz": [grid.nelx, grid.nely, grid.nelz]}
    if xPhys is None:
        xPhys = np.ones(grid.nel)
    return von_mises_stress(
        u.ravel(), xPhys, dimensions, materials, {"analysis": analysis}
    )


@pytest.mark.parametrize("nelz", [0, 2])
def test_uniaxial_tension_and_pure_shear(nelz: int):
    """Textbook cases: E * strain in tension, sqrt(3) * G * gamma in shear."""
    grid = StructuredGrid(4, 3, nelz)
    nodes = _nodes(grid)
    strain = 1e-3

    tension = -0.3 * strain * nodes
    tension[:, 0] = strain * nodes[:, 0]
    np.testing.assert_allclose(_stress(tension, grid), 2.0 * strain)

    shear = np.zeros_like(nodes)
    shear[:, 0] = strain * nodes[:, 1]
    shear_modulus = 2.0 / (2 * 1.3)
    np.testing.assert_allclose(
        _stress(shear, grid), np.sqrt(3) * shear_modulus * strain
    )


def test_large_rotation_is_stress_free_in_the_nonlinear_analysis():
    """A rigid rotation strains nothing, whatever its amplitude."""
    grid = StructuredGrid(4, 3)
    nodes = _nodes(grid)
    c, s = np.cos(1.0), np.sin(1.0)
    u = nodes @ np.array([[c, s], [-s, c]]) - nodes
    np.testing.assert_allclose(_stress(u, grid, "Nonlinear"), 0.0, atol=1e-12)
    assert _stress(u, grid, "Linear").min() > 0.1


@pytest.mark.parametrize("dims", [(4, 3, 0), (3, 4, 2)])
def test_matches_the_solver_strain_and_material_law(dims: tuple):
    """Same strain and constitutive law as the finite element solver."""
    grid = StructuredGrid(*dims)
    fem = NonlinearFEM(grid, nu=[0.3])
    u = 0.1 * np.random.default_rng(0).random(grid.ndof)
    nodal = u[fem.edofMat].reshape(grid.nel, -1, grid.ndim)
    # The mean over the Gauss points is the gradient at the element center.
    H = np.mean([fem._displacement_gradient(nodal, g) for g in fem._gradients], axis=0)
    S = 2.0 * fem._stress_tensor(fem._strain(H) @ fem._D0[0].T)
    pad = 3 - grid.ndim
    S = np.pad(S, ((0, 0), (0, pad), (0, pad)))
    deviator = S - np.trace(S, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
    expected = np.sqrt(1.5 * (deviator**2).sum(axis=(1, 2)))
    np.testing.assert_allclose(_stress(u, grid, "Nonlinear"), expected)


def test_density_and_materials():
    """Void has no stress; densities and moduli weight the materials."""
    grid = StructuredGrid(3, 1)
    u = np.zeros((grid.nnodes, 2))
    u[:, 0] = 1e-3 * _nodes(grid)[:, 0]
    solid = _stress(u, grid)[0]

    partial = _stress(u, grid, xPhys=np.array([1.0, 0.64, 0.3]))
    np.testing.assert_allclose(partial, [solid, 0.8 * solid, np.nan])

    materials = {"E": [2.0, 1.0], "nu": [0.3, 0.3]}
    x = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    multi = _stress(u, grid, xPhys=x, materials=materials)
    np.testing.assert_allclose(multi, [solid, 0.5 * solid, np.nan])


def test_save_stress_map(tmp_path):
    """The map is written in 2D and 3D; a design without material is an error."""
    for dims in ([4, 3, 0], [4, 3, 2]):
        nel = 12 * max(1, dims[2])
        stress = np.linspace(0.0, 1.0, nel)
        stress[0] = np.nan
        path = tmp_path / f"{dims[2]}.png"
        assert exporters.save_stress_as_png(stress, dims, str(path)) == (True, None)
        assert path.stat().st_size > 0
    success, error = exporters.save_stress_as_png(
        np.full(12, np.nan), [4, 3, 0], str(tmp_path / "none.png")
    )
    assert not success
    assert error
