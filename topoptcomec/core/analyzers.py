# topoptcomec/core/analyzers.py
# MIT License - Copyright (c) 2025-2027 Luc Prevost
# Analyze a mechanism.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import numpy.typing as npt

from topoptcomec.core import preset_format
from topoptcomec.core.grid import StructuredGrid

# Type aliases
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def _checkerboard(x: FloatArray) -> bool:
    """
    Detect checkerboard patterns in a binaryized density field.

    Parameters
    ----------
    x : FloatArray
        Binary or continuous spatial field. Values are interpreted by
        thresholding at 0.5.

    Returns
    -------
    bool
        True if a checkerboard-like pattern is detected, False otherwise.
    """
    xbin = (x > 0.5).astype(np.int8)

    if xbin.ndim == 2:
        mask1 = np.array(
            [
                [0, 1, 0],
                [1, 0, 1],
                [0, 1, 0],
            ],
            dtype=bool,
        )
    elif xbin.ndim == 3:
        mask1 = np.array(
            [
                [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                [[1, 0, 1], [0, 1, 0], [1, 0, 1]],
                [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
            ],
            dtype=bool,
        )
    else:
        raise ValueError("Input must be 2D or 3D.")

    mask2 = ~mask1

    # A grid smaller than the mask cannot contain a checkerboard; skipping the
    # sliding window also avoids "window shape cannot be larger than input".
    if any(size < mask for size, mask in zip(xbin.shape, mask1.shape)):
        return False

    windows = np.lib.stride_tricks.sliding_window_view(xbin, mask1.shape)

    return bool(
        np.any(np.all(windows == mask1, axis=tuple(range(-xbin.ndim, 0))))
        or np.any(np.all(windows == mask2, axis=tuple(range(-xbin.ndim, 0))))
    )


def _watertight(x: FloatArray) -> bool:
    """
    Test whether the solid region is a single connected component.

    Parameters
    ----------
    x : FloatArray
        Spatial density field (binary or continuous). Values are thresholded
        at 0.5 prior to connectivity analysis.

    Returns
    -------
    bool
        True when exactly one connected component exists, False otherwise.
    """
    xbin = (x > 0.5).astype(int)
    from scipy.ndimage import generate_binary_structure, label

    # Define a structure to consider diagonal connections as touching
    structure = generate_binary_structure(rank=xbin.ndim, connectivity=xbin.ndim)
    _, n = label(xbin, structure=structure)
    return n == 1  # If there is only one connected component (connex), it is watertight


def _thresholded(xPhys: FloatArray) -> bool:
    """
    Determine whether the density field is mostly near binary values.

    .. math::

        g = \\frac{1}{n_e}\\sum_e \\min(\\rho_e, 1 - \\rho_e)

    Values near zero indicate a near-discrete topology.

    Parameters
    ----------
    xPhys : FloatArray
        Density field (can be multi-material where values are in [0,1]).

    Returns
    -------
    bool
        True if the field appears thresholded, False otherwise.
    """
    # This should be close to 0 (worst case is 0.5 where all elements are at 0.5)
    mean: float = np.mean(np.minimum(xPhys, 1.0 - xPhys))
    return bool(mean < 0.1)


@dataclass(frozen=True)
class Performance:
    """
    Displacements at the ports, in length units (grid steps).

    Attributes
    ----------
    input_displacement : float | None
        Mean travel of the input ports along their force; None without input.
    output_displacement : float | None
        Mean travel of the output ports along the requested direction (negative
        when they move the opposite way); None for rigid structures.
    displacement_ratio : float | None
        Output over input displacement (geometric advantage); None for rigid
        structures and when the input does not move.
    """

    input_displacement: float | None
    output_displacement: float | None
    displacement_ratio: float | None


def measure_performance(u: FloatArray, Dimensions: dict, Forces: dict) -> Performance:
    """
    Measure how far the input and output ports move.

    Parameters
    ----------
    u : FloatArray
        Displacement vector returned by the solver (DOFs,), single combined
        load case.
    Dimensions : dict
        Dimensions dictionary (contains `nelxyz`).
    Forces : dict
        Forces dictionary with the input/output force definitions.

    Returns
    -------
    Performance
        Mean input and output displacements, and their ratio.
    """
    nelx, nely, nelz = (int(v) for v in Dimensions["nelxyz"])
    grid = StructuredGrid(nelx, nely, max(0, nelz))

    def mean_travel(*keys: str) -> float | None:
        """Mean displacement of the ports, signed along each load."""
        loads = preset_format.parse_loads(Forces, *keys, grid.is_3d)
        if not loads:
            return None
        dofs = [
            grid.dofs_per_node * grid.node_index(load.x, load.y, load.z) + load.axis
            for load in loads
        ]
        return float(np.mean(u[dofs] * [load.sign for load in loads]))

    mean_in = mean_travel("fix", "fiy", "fiz", "fidir", "finorm")
    mean_out = mean_travel("fox", "foy", "foz", "fodir", "fonorm")
    ratio = None
    if mean_in is not None and mean_out is not None and abs(mean_in) > 1e-12:
        ratio = mean_out / mean_in
    return Performance(mean_in, mean_out, ratio)


def analyze(
    xPhys: FloatArray,
    Dimensions: dict,
    progress_callback: Callable[[int], bool] | None = None,
) -> tuple[bool, bool, bool]:
    """
    Run a series of quick, independent analyses on a design.

    The function computes three boolean indicators:
    - contains_checkerboard: detection of local checkerboard artifacts
    - is_watertight: whether the solid region is a single connected component
    - is_thresholded: whether the density field is near-binary

    The `progress_callback` can be used to interrupt long-running analysis
    (it will be called with increasing step indices and should return True
    to request cancellation).

    Parameters
    ----------
    xPhys : FloatArray
        Density field produced by the optimizer (can be multi-material).
    Dimensions : dict
        Dimensions dictionary (contains `nelxyz`).
    progress_callback : callable or None
        Optional callback called with step index; if it returns True the
        analysis will stop early and the partial results will be returned.

    Returns
    -------
    tuple(bool, bool, bool)
        (contains_checkerboard, is_watertight, is_thresholded)
    """
    xPhys_copy: FloatArray = xPhys.copy()
    if xPhys.ndim == 2:
        xPhys_copy = np.clip(xPhys_copy.sum(axis=0, keepdims=True), 0.0, 1.0)
    nelx, nely, nelz = (int(v) for v in Dimensions["nelxyz"])
    x: FloatArray = StructuredGrid(nelx, nely, max(0, nelz)).to_spatial(xPhys_copy)

    checks = [
        partial(_checkerboard, x),
        partial(_watertight, x),
        partial(_thresholded, xPhys),
    ]

    results: list[bool] = []

    for step, check in enumerate(checks, start=1):
        results.append(check())
        if progress_callback and progress_callback(step):
            print("Analysis stopped by user.")
            # Fill remaining checks with False
            results.extend([False] * (len(checks) - len(results)))
            break

    return tuple(results)
