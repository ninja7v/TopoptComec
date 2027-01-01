# tests/test_analyzers.py
# MIT License - Copyright (c) 2025-2027 Luc Prevost
# Tests for the analyzers.

import json
from pathlib import Path

import numpy as np
import pytest

from topoptcomec.core import analyzers


# Helper function to load the presets file for the test
def _load_presets():
    """Finds and loads the presets.json file."""
    # Go up two directories from this test file to find the project root
    presets_path = Path(__file__).parent / "presets_test.json"
    with open(presets_path, "r") as f:
        presets_data = json.load(f)

    # Return the presets as a list of tuples for pytest
    return presets_data.items()


@pytest.mark.parametrize("preset_name, preset_params", _load_presets())
def test_analysis_with_presets(preset_name: str, preset_params: dict):
    """Unit Test: Runs the 2D/3D optimizer with a given preset."""
    nelx, nely, nelz = preset_params["Dimensions"]["nelxyz"]

    # Generate a mock result
    nel = nelx * nely * max(1, nelz)
    p = (
        1 / preset_params["Dimensions"]["volfrac"] - 1
    )  # f(x) = (x/volfrac)^p -> integral(f(x)) from 0 to nel = volfrac * nel
    x = np.linspace(0, 1, nel)
    densities = x**p
    np.random.shuffle(densities)
    result = densities

    # Test analyze function
    checks = analyzers.analyze(result, preset_params["Dimensions"])
    assert len(checks) == 3
    assert all(isinstance(v, bool) for v in checks)


def test_checkerboard():
    """Test checkerboard pattern analysis."""
    # Create a perfect 3x3 checkerboard pattern embedded in a larger grid
    x = np.zeros((5, 5))
    x[1, 1] = 1
    x[1, 3] = 1
    x[2, 2] = 1
    x[3, 1] = 1
    x[3, 3] = 1
    assert analyzers._checkerboard(x) is True, "Checkerboard should have been detected"
    x = np.ones((5, 5))
    assert analyzers._checkerboard(x) is False, (
        "Checkerboard shouldn't have been detected"
    )
    x = np.ones((4, 4, 4))
    assert analyzers._checkerboard(x) is False, (
        "Checkerboard shouldn't have been detected"
    )


def test_watertight():
    """Test watertight analysis."""
    x = np.zeros((5, 5))
    x[1:4, 1:4] = 1.0
    assert analyzers._watertight(x) is True, "Watertighteness wrongly detected"
    x = np.zeros((10, 10))
    x[0, 0] = 1.0
    x[9, 9] = 1.0
    assert analyzers._watertight(x) is False, "Watertighteness wrongly detected"


def test_thresholded():
    """Test thresholded returns True for a fully binarized field."""
    x = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    assert analyzers._thresholded(x) is True
    x = np.full(100, 0.5)
    assert analyzers._thresholded(x) is False


def test_analyze_with_progress_callback_cancel():
    """Test analyze() cancels early when progress_callback returns True at step 1."""
    nelx, nely = 5, 5
    xPhys = np.random.rand(nelx * nely)
    Dimensions = {"nelxyz": [nelx, nely, 0]}

    def cancel_at_1(step: int) -> bool:
        return step >= 1

    result = analyzers.analyze(xPhys, Dimensions, progress_callback=cancel_at_1)
    # Should return early with False for watertight, thresholded
    assert len(result) == 3
    assert result[1] is False
    assert result[2] is False


def test_analyze_no_callback():
    """Test analyze() runs fully without a progress_callback."""
    nelx, nely = 5, 5
    xPhys = np.random.rand(nelx * nely)
    Dimensions = {"nelxyz": [nelx, nely, 0]}

    result = analyzers.analyze(xPhys, Dimensions)
    assert len(result) == 3
    assert all(isinstance(v, bool) for v in result)


def test_checkerboard_small_grids_are_supported():
    """Analysis must not fail when a grid is smaller than the 3x3 mask."""
    assert analyzers._checkerboard(np.ones((2, 5))) is False
    assert analyzers._checkerboard(np.ones((1, 1))) is False
    assert analyzers._checkerboard(np.ones((5, 5, 2))) is False
    assert analyzers._checkerboard(np.ones((5, 5, 1))) is False


def test_checkerboard_still_detected_on_large_grids():
    """The small-grid guard must not disable the actual detection."""
    field = np.indices((5, 5)).sum(axis=0) % 2
    assert analyzers._checkerboard(field) is True
    field_3d = np.indices((5, 5, 5)).sum(axis=0) % 2
    assert analyzers._checkerboard(field_3d) is True


def _ports(fodir: list[str]) -> dict:
    """One input (+x at node (0, 1)) and one output per ``fodir`` at x=2."""
    n = len(fodir)
    return {
        "fix": [0],
        "fiy": [1],
        "fiz": [0],
        "fidir": ["X:\u2192"],
        "finorm": [0.01],
        "fox": [2] * n,
        "foy": list(range(n)),
        "foz": [0] * n,
        "fodir": fodir,
        "fonorm": [0.01] * n,
    }


def test_measure_performance_averages_signed_port_travel():
    """Travels are signed along each load and averaged over the ports."""
    dimensions = {"nelxyz": [2, 2, 0]}
    u = np.zeros(2 * 9)
    u[2 * 1] = 0.5  # input node (0, 1), x
    u[2 * 6] = -2.0  # output node (2, 0), x
    u[2 * 7] = -1.0  # output node (2, 1), x

    toward = analyzers.measure_performance(
        u, dimensions, _ports(["X:\u2190", "X:\u2190"])
    )
    assert toward == analyzers.Performance(0.5, 1.5, 3.0)

    opposite = analyzers.measure_performance(u, dimensions, _ports(["X:\u2192"]))
    assert opposite == analyzers.Performance(0.5, -2.0, -4.0)


def test_measure_performance_without_a_ratio():
    """Rigid structures and motionless inputs have no displacement ratio."""
    dimensions = {"nelxyz": [2, 2, 0]}
    u = np.zeros(2 * 9)
    motionless = analyzers.measure_performance(u, dimensions, _ports(["X:\u2192"]))
    assert motionless == analyzers.Performance(0.0, 0.0, None)

    u[2 * 1] = 0.5
    rigid = analyzers.measure_performance(u, dimensions, _ports([]))
    assert rigid == analyzers.Performance(0.5, None, None)
