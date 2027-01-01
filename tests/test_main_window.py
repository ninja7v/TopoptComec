# tests/test_main_window.py
# MIT License - Copyright (c) 2025-2027 Luc Prevost
# Tests for the main window.

from unittest.mock import patch

import numpy as np
import pytest
import pyvista as pv
from PIL import Image
from PySide6.QtWidgets import QCheckBox

from topoptcomec.core.analyzers import measure_performance
from topoptcomec.exporters import STRESS_BAR_TITLE
from topoptcomec.gui.main_window import MainWindow
from topoptcomec.gui.workers import DisplacementWorker


@pytest.fixture(autouse=True)
def _prevent_loss_csv_writes():
    """Keep GUI unit tests from overwriting checked-in result histories."""
    with patch(
        "topoptcomec.gui.main_window.exporters.save_loss", return_value=(True, None)
    ):
        yield


# --- Test Cases for the Intelligent Comparison ---
p_base_2d = {
    "Dimensions": {"nelxyz": [60, 40, 0]},
    "Supports": {"sdim": ["Y", "X"], "sx": [0, 60], "sy": [20, 20], "sr": [0, 0]},
    "Forces": {
        "fix": [0, 100],
        "fiy": [30, 40],
        "fiz": [0, 0],
        "fidir": ["X:\u2192", "Y:\u2193"],
        "finorm": [0.01, 0.01],
        "fox": [20],
        "foy": [20],
        "foz": [0],
        "fodir": ["X:\u2192"],
        "fonorm": [0.01],
    },
    "Materials": {
        "E": [1.0],
        "nu": [0.25],
        "percent": [100],
        "color": ["#000000"],
        "init_type": 0,
    },
    "Regions": {},
    "Displacement": {"disp_factor": 1.0, "disp_iterations": 1},
}

p_inactive_support = {
    "Dimensions": {"nelxyz": [60, 40, 0]},
    "Supports": {
        "sdim": ["Y", "X", "-"],
        "sx": [0, 60, 0],
        "sy": [20, 20, 0],
        "sr": [0, 0, 0],
    },
    "Forces": {
        "fix": [0, 100],
        "fiy": [30, 40],
        "fiz": [0, 0],
        "fidir": ["X:\u2192", "Y:\u2193"],
        "finorm": [0.01, 0.01],
        "fox": [20],
        "foy": [20],
        "foz": [0],
        "fodir": ["X:\u2192"],
        "fonorm": [0.01],
    },
    "Materials": {
        "E": [1.0],
        "nu": [0.25],
        "percent": [100],
        "color": ["#000000"],
        "init_type": 0,
    },
    "Regions": {},
    "Displacement": {"disp_factor": 1.0, "disp_iterations": 1},
}

p_different_support = {
    "Dimensions": {"nelxyz": [60, 40, 0]},
    "Supports": {
        "sdim": ["Y", "X", "X"],
        "sx": [0, 60, 0],
        "sy": [20, 20, 0],
        "sr": [0, 0, 0],
    },
    "Forces": {
        "fix": [0, 100],
        "fiy": [30, 40],
        "fiz": [0, 0],
        "fidir": ["X:\u2192", "Y:\u2193"],
        "finorm": [0.01, 0.01],
        "fox": [20],
        "foy": [20],
        "foz": [0],
        "fodir": ["X:\u2192"],
        "fonorm": [0.01],
    },
    "Materials": {
        "E": [1.0],
        "nu": [0.25],
        "percent": [100],
        "color": ["#000000"],
        "init_type": 0,
    },
    "Regions": {},
    "Displacement": {"disp_factor": 1.0, "disp_iterations": 1},
}

p_inactive_force = {
    "Dimensions": {"nelxyz": [60, 40, 0]},
    "Supports": {"sdim": ["Y", "X"], "sx": [0, 60], "sy": [20, 20], "sr": [0, 0]},
    "Forces": {
        "fix": [0, 100, 0],
        "fiy": [30, 40, 0],
        "fiz": [0, 0, 0],
        "fidir": ["X:\u2192", "Y:\u2193", "-"],
        "finorm": [0.01, 0.01, 0.0],
        "fox": [20],
        "foy": [20],
        "foz": [0],
        "fodir": ["X:\u2192"],
        "fonorm": [0.01],
    },
    "Materials": {
        "E": [1.0],
        "nu": [0.25],
        "percent": [100],
        "color": ["#000000"],
        "init_type": 0,
    },
    "Regions": {},
    "Displacement": {"disp_factor": 1.0, "disp_iterations": 1},
}

p_different_force = {
    "Dimensions": {"nelxyz": [60, 40, 0]},
    "Supports": {
        "sdim": ["Y", "X", "-"],
        "sx": [0, 60, 0],
        "sy": [20, 20, 0],
        "sr": [0, 0, 0],
    },
    "Forces": {
        "fix": [0, 100, 0],
        "fiy": [30, 40, 0],
        "fiz": [0, 0, 0],
        "fidir": ["X:\u2192", "Y:\u2193", "Y:\u2193"],
        "finorm": [0.01, 0.01, 0.0],
        "fox": [20],
        "foy": [20],
        "foz": [0],
        "fodir": ["X:\u2192"],
        "fonorm": [0.01],
    },
    "Materials": {
        "E": [1.0],
        "nu": [0.25],
        "percent": [100],
        "color": ["#000000"],
        "init_type": 0,
    },
    "Regions": {},
    "Displacement": {"disp_factor": 1.0, "disp_iterations": 1},
}

p_inactive_region = {
    "Dimensions": {"nelxyz": [60, 40, 0]},
    "Supports": {"sdim": ["Y", "X"], "sx": [0, 60], "sy": [20, 20], "sr": [0, 0]},
    "Forces": {
        "fix": [0, 100],
        "fiy": [30, 40],
        "fiz": [0, 0],
        "fidir": ["X:\u2192", "Y:\u2193"],
        "finorm": [0.01, 0.01],
        "fox": [20],
        "foy": [20],
        "foz": [0],
        "fodir": ["X:\u2192"],
        "fonorm": [0.01],
    },
    "Regions": {
        "rshape": ["-"],
        "rstate": ["Void"],
        "rradius": [5],
        "rx": [30],
        "ry": [20],
        "rz": [0],
    },
    "Materials": {
        "E": [1.0],
        "nu": [0.25],
        "percent": [100],
        "color": ["#000000"],
        "init_type": 0,
    },
    "Displacement": {"disp_factor": 1.0, "disp_iterations": 1},
}

p_different_region = {
    "Dimensions": {"nelxyz": [60, 40, 0]},
    "Supports": {"sdim": ["Y", "X", "-"], "sx": [0, 60], "sy": [20, 20], "sr": [0, 0]},
    "Forces": {
        "fix": [0, 100],
        "fiy": [30, 40],
        "fiz": [0, 0],
        "fidir": ["X:\u2192", "Y:\u2193"],
        "finorm": [0.01, 0.01],
        "fox": [20],
        "foy": [20],
        "foz": [0],
        "fodir": ["X:\u2192"],
        "fonorm": [0.01],
    },
    "Regions": {
        "rshape": ["□"],
        "rstate": ["Material 1"],
        "rradius": [5],
        "rx": [25],
        "ry": [20],
        "rz": [0],
    },
    "Materials": {
        "E": [1.0],
        "nu": [0.25],
        "percent": [100],
        "color": ["#000000"],
        "init_type": 0,
    },
    "Displacement": {"disp_factor": 1.0, "disp_iterations": 1},
}

p_different_material = {
    "Dimensions": {"nelxyz": [60, 40, 0]},
    "Supports": {"sdim": ["Y", "X"], "sx": [0, 60], "sy": [20, 20], "sr": [0, 0]},
    "Forces": {
        "fix": [0, 100],
        "fiy": [30, 40],
        "fiz": [0, 0],
        "fidir": ["X:\u2192", "Y:\u2193"],
        "finorm": [0.01, 0.01],
        "fox": [20],
        "foy": [20],
        "foz": [0],
        "fodir": ["X:\u2192"],
        "fonorm": [0.01],
    },
    "Materials": {
        "E": [3.0],
        "nu": [0.4],
        "percent": [100],
        "color": ["#000000"],
        "init_type": 0,
    },
    "Regions": {},
    "Displacement": {"disp_factor": 1.0, "disp_iterations": 1},
}
# A preset that is truly different
p_different = {
    "Dimensions": {"nelxyz": [80, 50, 0]},
    "Supports": {"sdim": ["X", "Y"], "sx": [0, 60], "sy": [20, 20], "sr": [0, 0]},
    "Forces": {
        "fix": [0, 100, 0],
        "fiy": [30, 40, 0],
        "fiz": [0, 0, 0],
        "fidir": ["X:\u2192", "Y:\u2193", "-"],
        "finorm": [0.01, 0.01, 0.0],
        "fox": [20],
        "foy": [20],
        "foz": [0],
        "fodir": ["X:\u2192"],
        "fonorm": [0.01],
    },
    "Materials": {
        "E": [2.0],
        "nu": [0.25],
        "percent": [100],
        "color": ["#000500"],
        "init_type": 0,
    },
    "Regions": {
        "rshape": ["□"],
        "rstate": ["Material 1"],
        "rradius": [7],
        "rx": [20],
        "ry": [30],
        "rz": [0],
    },
    "Displacement": {"disp_factor": 1.0, "disp_iterations": 1},
}

_optimizer_base = {
    "filter_type": "Sensitivity",
    "filter_radius_min": 1.3,
    "penal": 3.0,
    "eta": 0.3,
    "max_change": 0.05,
    "n_it": 30,
    "solver": "Auto",
}

p_with_optimizer = {**p_base_2d, "Optimizer": dict(_optimizer_base)}

# Same optimizer plus the UI-only save_frames key: must stay equivalent.
p_optimizer_ui_only = {
    **p_base_2d,
    "Optimizer": {**_optimizer_base, "save_frames": True},
}

# One optimizer value changed: must NOT be equivalent (regression: the
# Optimizer section was once ignored by the comparison, so editing it did
# not deselect the active preset).
p_different_optimizer = {
    **p_base_2d,
    "Optimizer": {**_optimizer_base, "n_it": 60},
}


@pytest.mark.parametrize(
    "p1, p2, expected",
    [
        (p_base_2d, p_base_2d, True),  # Should equal itself
        (
            p_base_2d,
            p_inactive_support,
            True,
        ),  # Should be equivalent despite extra inactive support
        (p_base_2d, p_different_support, False),  # Should be different
        (
            p_base_2d,
            p_inactive_force,
            True,
        ),  # Should be equivalent despite extra inactive force
        (p_base_2d, p_different_force, False),  # Should be different
        (
            p_base_2d,
            p_inactive_region,
            True,
        ),  # Should be equivalent despite extra inactive region
        (p_base_2d, p_different_region, False),  # Should be different
        (p_base_2d, p_different_material, False),  # Should be different
        (p_base_2d, p_different, False),  # Should be different
        (p_with_optimizer, p_with_optimizer, True),  # Should equal itself
        (
            p_with_optimizer,
            p_optimizer_ui_only,
            True,
        ),  # Equivalent despite the UI-only save_frames key
        (
            p_with_optimizer,
            p_different_optimizer,
            False,
        ),  # Changing an optimizer value must deselect the preset
    ],
)
def test_are_parameters_equivalent(qt_app, p1: dict, p2: dict, expected: bool):
    """Unit Test: Tests the intelligent parameter comparison function."""
    # We need a MainWindow instance to get access to the method
    window: MainWindow = MainWindow()
    assert window._are_parameters_equivalent(p1, p2) == expected
    window.close()


def test_gather_and_apply_parameters(qt_app):
    """Unit Test: Checks if gathering and applying parameters works correctly."""
    window: MainWindow = MainWindow()

    # 1. Get the initial parameters from the UI
    initial_params: dict = window._gather_parameters()

    # 2. Modify a known value in the dictionary
    modified_params: dict = initial_params.copy()
    modified_params["Dimensions"]["nelxyz"] = [100, 80, 10]
    modified_params["Supports"]["sx"][0] = 50

    # 3. Add regions (simulate a preset with multiple regions)
    if "Regions" not in modified_params:
        modified_params["Regions"] = {}
    modified_params["Regions"]["rshape"] = ["□", "◯"]
    modified_params["Regions"]["rstate"] = ["Void", "Material 1"]
    modified_params["Regions"]["rradius"] = [5, 10]
    modified_params["Regions"]["rx"] = [10, 20]
    modified_params["Regions"]["ry"] = [10, 20]
    modified_params["Regions"]["rz"] = [0, 0]

    # 4. Apply these modified parameters back to the UI
    window._apply_parameters(modified_params)

    # 5. Gather the parameters from the UI again
    new_params_from_ui = window._gather_parameters()

    # 6. Assert that the UI state now matches the modified parameters
    assert new_params_from_ui["Dimensions"]["nelxyz"] == [100, 80, 10]
    assert new_params_from_ui["Supports"]["sx"][0] == 50
    assert len(new_params_from_ui["Regions"]["rshape"]) == 2
    assert new_params_from_ui["Regions"]["rshape"][1] == "◯"
    assert new_params_from_ui["Regions"]["rradius"][1] == 10
    window.close()


def test_save_result(qt_app):
    """Unit Test: Checks if the save result function works without error."""
    window: MainWindow = MainWindow()

    # Mock result data
    window.xPhys: np.ndarray = np.array([0.5] * 100)
    window.last_params["Dimensions"]: dict = {"nelxyz": (10, 10, 0)}

    with patch("PySide6.QtWidgets.QFileDialog.getSaveFileName") as mock_dialog:
        mock_dialog.return_value = ("results/test.png", "PNG")
        with patch.object(window, "_save_screenshot"):
            window._save_result_as("png")  # Should not raise


def test__on_visibility_toggled(qt_app):
    """Test visibility toggled ."""
    window: MainWindow = MainWindow()
    vis_btn: QCheckBox = window.sections["Dimensions"].visibility_button
    vis_btn.setChecked(False)
    assert vis_btn.toolTip() == "Element is hidden. Click to show."
    vis_btn.setChecked(True)
    assert vis_btn.toolTip() == "Element is visible. Click to hide."
    window.close()


@patch("topoptcomec.gui.main_window.result_cache.save_density_cache")
def test_handle_optimization_results(mock_save_cache, qt_app):
    """Test that _handle_optimization_results sets xPhys and enables buttons."""
    import numpy as np

    window: MainWindow = MainWindow()
    nelx, nely = window.last_params["Dimensions"]["nelxyz"][:2]
    nel: int = nelx * nely
    ndof: int = 2 * (nelx + 1) * (nely + 1)
    mock_xPhys: np.ndarray = np.ones(nel)
    mock_u: np.ndarray = np.ones((ndof, 1))

    window._handle_optimization_results((mock_xPhys, mock_u))

    np.testing.assert_array_equal(window.xPhys, mock_xPhys)
    np.testing.assert_array_equal(window.u, mock_u[:, 0])
    assert window.footer.create_button.isEnabled()
    assert window.footer.binarize_button.isEnabled()
    assert window.footer.save_button.isEnabled()
    assert window.analysis_widget.run_analysis_button.isEnabled()
    assert window.displacement_widget.run_disp_button.isEnabled()
    window.close()


def test_handle_optimization_error(qt_app):
    """Test that _handle_optimization_error re-enables buttons and shows message."""
    window: MainWindow = MainWindow()

    with patch("PySide6.QtWidgets.QMessageBox.critical") as mock_msg:
        window._handle_optimization_error("Something went wrong")

    mock_msg.assert_called_once()
    assert window.footer.create_button.isEnabled()
    window.close()


def test_toggle_theme(qt_app):
    """Test toggling the theme between dark and light."""
    window: MainWindow = MainWindow()
    initial_theme: str = window.current_theme
    window._toggle_theme()
    assert window.current_theme != initial_theme
    window._toggle_theme()
    assert window.current_theme == initial_theme
    window.close()


def test_run_optimization_validation_error(qt_app):
    """Test that _run_optimization shows error when validation fails."""
    window: MainWindow = MainWindow()
    # Force an invalid parameter: set all dimensions to zero
    window.last_params: dict = window._gather_parameters()
    window.last_params["Dimensions"]["nelxyz"] = [0, 0, 0]

    with patch("PySide6.QtWidgets.QMessageBox.critical") as mock_msg:
        window._run_optimization()

    mock_msg.assert_called_once()
    window.close()


def test_binarize(qt_app):
    """Test that binarize does nothing when no xPhys exists."""
    window: MainWindow = MainWindow()
    # No xPhys exists
    window.xPhys = None
    window._on_binarize_clicked()  # Should not raise

    # xPhys exists
    import numpy as np

    nelx, nely = window.last_params["Dimensions"]["nelxyz"][:2]
    nel: int = nelx * nely
    window.xPhys = np.linspace(0.1, 0.9, nel)
    window._on_binarize_clicked()
    assert set(np.unique(window.xPhys)).issubset({0.0, 1.0})
    window.close()


def test_stop_optimization_no_worker(qt_app):
    """Test that _stop_optimization does nothing when no worker exists."""
    window: MainWindow = MainWindow()
    window.worker = None
    # Should not raise
    window._stop_optimization()
    window.close()


def test_style_plot_default(qt_app):
    """Test that style_plot_default sets the plot background to white."""
    window: MainWindow = MainWindow()
    window._style_plot_default()
    assert window.plotter.background_color.float_rgb == (1.0, 1.0, 1.0)
    window.close()


@pytest.mark.skipif(pv.OFF_SCREEN, reason="off-screen plotters have no interactor")
def test_update_camera_uses_non_rotating_2d_style(qt_app):
    """2D plots use image interaction while 3D plots retain trackball rotation."""
    window: MainWindow = MainWindow()
    window._camera_mode = None
    window._camera_dims = None

    with patch.object(window.plotter, "enable_image_style") as image_style:
        window._update_camera(False, (10, 8, 0))
    image_style.assert_called_once_with()

    with patch.object(window.plotter, "enable_trackball_style") as trackball_style:
        window._update_camera(True, (10, 8, 4))
    trackball_style.assert_called_once_with()
    window.close()


def test_update_optimization_progress(qt_app):
    """Test that _update_optimization_progress sets progress bar value."""
    window: MainWindow = MainWindow()
    window.progress_bar.setRange(0, 100)
    window.progress_bar.setVisible(True)
    window._update_optimization_progress(42, 1.234, 0.001)
    assert window.progress_bar.value() == 42
    assert window.loss_history == [(42, 1.234)]
    window.close()


def test_handle_analysis_finished(qt_app):
    """Test that _handle_analysis_finished updates the analysis widget."""
    window: MainWindow = MainWindow()
    results: tuple = (True, False, True)
    dimensions, forces = window.last_params["Dimensions"], window.last_params["Forces"]
    nelx, nely, nelz = dimensions["nelxyz"]
    nodes = (nelx + 1) * (nely + 1) * (nelz + 1)
    window.u = np.random.default_rng(0).random(nodes * (3 if nelz else 2))
    window._handle_analysis_finished(results)
    expected = measure_performance(window.u, dimensions, forces)
    assert (
        window.analysis_widget.input_displacement_result.text()
        == f"{expected.input_displacement:.3g}"
    )
    assert window.analysis_widget.checkerboard_result.text() == "yes"
    assert window.analysis_widget.watertight_result.text() == "no"
    assert window.analysis_widget.threshold_result.text() == "yes"
    assert window.footer.create_button.isEnabled()
    window.close()


def test_stress_map_follows_the_result(qt_app):
    """The map needs an analysis, replaces the material and never goes stale."""
    window: MainWindow = MainWindow()
    checkbox = window.analysis_widget.stress_map_cb
    assert not checkbox.isEnabled()

    nelx, nely, nelz = window.last_params["Dimensions"]["nelxyz"]
    n_mat = len(window.last_params["Materials"]["E"])
    nel = nelx * nely * max(1, nelz)
    nodes = (nelx + 1) * (nely + 1) * (nelz + 1)
    window.xPhys = np.ones(nel) if n_mat == 1 else np.full((n_mat, nel), 1 / n_mat)
    window.u = np.random.default_rng(0).random(nodes * (3 if nelz else 2))
    window.xPhys_valid = True
    window._handle_analysis_finished((False, True, True))
    assert float(window.analysis_widget.max_stress_result.text()) > 0
    assert checkbox.isEnabled()

    checkbox.setChecked(True)
    assert STRESS_BAR_TITLE in window.plotter.scalar_bars
    checkbox.setChecked(False)
    assert STRESS_BAR_TITLE not in window.plotter.scalar_bars

    # During a movement, the frames keep the view until it is reset.
    window.worker = DisplacementWorker(window.last_params, window.xPhys, window.u)
    window.is_displaying_deformation = True
    checkbox.setChecked(True)
    assert window.is_displaying_deformation
    window.worker = None
    window._reset_displacement_view()
    assert STRESS_BAR_TITLE in window.plotter.scalar_bars

    window._on_binarize_clicked()  # another design: a new analysis is needed
    assert STRESS_BAR_TITLE not in window.plotter.scalar_bars
    assert not checkbox.isChecked()
    assert not checkbox.isEnabled()
    assert window.analysis_widget.max_stress_result.text() == "-"
    window.close()


def test_handle_analysis_error(qt_app):
    """Test that _handle_analysis_error re-enables buttons."""
    window: MainWindow = MainWindow()

    with patch("PySide6.QtWidgets.QMessageBox.critical") as mock_msg:
        window._handle_analysis_error("Analysis failed badly")

    mock_msg.assert_called_once()
    assert window.analysis_widget.run_analysis_button.isEnabled()
    window.close()


def test_handle_displacement_finished(qt_app):
    """Test _handle_displacement_finished updates UI state."""
    window = MainWindow()
    window._handle_displacement_finished("Done")
    assert window.is_displaying_deformation is True
    assert window.footer.create_button.isEnabled()
    window.close()


def test_displacement_frames_become_an_animation(qt_app, tmp_path, monkeypatch):
    """Saved frames are assembled once, when the run finishes."""
    monkeypatch.chdir(tmp_path)
    window: MainWindow = MainWindow()

    def fake_screenshot(filename: str) -> None:
        Image.new("RGB", (20, 10), (40 * window.progress_bar.value(), 0, 0)).save(
            filename
        )

    window.progress_bar.setRange(0, 3)
    with (
        patch.object(window.preset.presets_combo, "currentText", return_value="P"),
        patch.object(window, "_save_screenshot", fake_screenshot),
    ):
        for iteration in (0, 1, 2, 2):
            window.progress_bar.setValue(iteration)
            window._save_frame("displacement")
        window._handle_displacement_finished("Done")

    with Image.open(tmp_path / "results" / "P" / "P_displacement.gif") as image:
        assert image.n_frames == 4  # 0, 1, 2, then back to 1
    assert window._saved_frames == []
    window.close()


def test_handle_displacement_error(qt_app):
    """Test handle_displacement_error re-enables buttons."""
    window = MainWindow()

    with patch("PySide6.QtWidgets.QMessageBox.critical") as mock_msg:
        window._handle_displacement_error("Displacement crashed")

    mock_msg.assert_called_once()
    assert window.displacement_widget.run_disp_button.isEnabled()
    window.close()


def test_low_density_validation(qt_app):
    """Test that low density result is detected as invalid and blocks run buttons."""
    from unittest.mock import patch

    import numpy as np

    window: MainWindow = MainWindow()
    # At startup the plot may show a cached preset result; this test needs the
    # no-result state that exists before any optimization has been displayed.
    window.xPhys = None
    window.u = None
    window.xPhys_valid = False
    # At startup the plot shows the initial density field, but no optimization
    # result has been produced yet, so no result-dependent action is enabled.
    assert window.xPhys_valid is False

    # 1. Test handle results with low density (< 1%)
    nelx: int
    nely: int
    nelx, nely = window.last_params["Dimensions"]["nelxyz"][:2]
    nel: int = nelx * nely
    mock_xPhys_empty: np.ndarray = np.zeros(nel)
    mock_u: np.ndarray = np.ones((2 * (nelx + 1) * (nely + 1), 1))

    with patch("PySide6.QtWidgets.QMessageBox.warning") as mock_warning:
        window._handle_optimization_results((mock_xPhys_empty, mock_u))

    assert window.xPhys_valid is False
    mock_warning.assert_called_once()
    assert not window.analysis_widget.run_analysis_button.isEnabled()
    assert not window.displacement_widget.run_disp_button.isEnabled()

    # 2. Test run buttons are blocked when invalid
    with patch("PySide6.QtWidgets.QMessageBox.warning") as mock_warning_disp:
        window._run_displacement()
    mock_warning_disp.assert_called_once()

    with patch("PySide6.QtWidgets.QMessageBox.warning") as mock_warning_anal:
        window._run_analysis()
    mock_warning_anal.assert_called_once()

    # 3. Test handle results with valid density (>= 1%)
    mock_xPhys_valid = np.ones(nel)
    with patch("topoptcomec.gui.main_window.result_cache.save_density_cache"):
        window._handle_optimization_results((mock_xPhys_valid, mock_u))

    assert window.xPhys_valid is True
    assert window.analysis_widget.run_analysis_button.isEnabled()
    assert window.displacement_widget.run_disp_button.isEnabled()

    # 4. Test binarization resulting in low density
    # Set xPhys to values just below threshold 0.5, so they binarize to 0.0
    window.xPhys: np.ndarray = np.ones(nel) * 0.4
    with patch("PySide6.QtWidgets.QMessageBox.warning"):
        window._on_binarize_clicked()

    assert window.xPhys_valid is False
    assert not window.analysis_widget.run_analysis_button.isEnabled()
    assert not window.displacement_widget.run_disp_button.isEnabled()

    window.close()


def test_preset_switch_reinitializes_the_density_field(qt_app, tmp_path, monkeypatch):
    """Regression: switching to a preset with another grid crashed the plot.

    ``_apply_parameters`` runs inside the preset combo's ``activated`` slot,
    so ``sender()`` is the combo and the density-reset branch was skipped.
    The previous preset's density field was then reshaped with the new
    dimensions: "cannot reshape array of size 16200 into shape (100,60,3)".
    """
    from topoptcomec import result_cache

    # Keep the test independent from cached results already on disk.
    monkeypatch.setattr(
        result_cache,
        "cache_path",
        lambda base_dir, name: tmp_path / name / f"{name}_density_field.npz",
    )
    window = MainWindow()
    combo = window.preset.presets_combo
    start = combo.findText("ForceInverter_2D")
    target = combo.findText("Gripper_2D")
    if start == -1 or target == -1:
        window.close()
        pytest.skip("Required presets are not available")

    # First preset: no optimization result, only the initialized preview.
    combo.setCurrentIndex(start)
    combo.activated.emit(start)
    assert window.u is None
    assert window.xPhys.shape[-1] == 150 * 100

    # Switch to a preset with another grid: must not keep the stale field.
    combo.setCurrentIndex(target)
    combo.activated.emit(target)

    nelx, nely, nelz = window.last_params["Dimensions"]["nelxyz"]
    assert [nelx, nely, nelz] == [200, 120, 0]
    assert window.xPhys is not None
    assert window.xPhys.shape[-1] == nelx * nely * (nelz if nelz > 0 else 1)

    # Same-size presets must refresh the preview too: a matching shape is not
    # proof that the density field belongs to the newly selected preset.
    bridge = combo.findText("Bridge_2D")
    shelf = combo.findText("Shelf_2D")
    if bridge != -1 and shelf != -1:
        combo.setCurrentIndex(bridge)
        combo.activated.emit(bridge)
        window.xPhys = np.full_like(window.xPhys, 0.123)
        combo.setCurrentIndex(shelf)
        combo.activated.emit(shelf)
        assert not np.allclose(window.xPhys, 0.123)
        np.testing.assert_allclose(window.xPhys, 0.3)
    window.close()


def test_optimizer_change_deselects_preset(qt_app):
    """Regression: editing any Optimizer widget must deselect the active
    preset (comparison must include the Optimizer section AND every
    optimizer widget must be wired to on_parameter_changed)."""
    window: MainWindow = MainWindow()
    combo = window.preset.presets_combo
    if combo.count() < 2:
        window.close()
        pytest.skip("No presets available")

    changes = [
        lambda: window.optimizer_widget.opt_n_it.setValue(
            window.optimizer_widget.opt_n_it.value() + 5
        ),
        lambda: window.optimizer_widget.opt_solver.setCurrentIndex(
            (window.optimizer_widget.opt_solver.currentIndex() + 1)
            % window.optimizer_widget.opt_solver.count()
        ),
        lambda: window.optimizer_widget.opt_ft.setCurrentIndex(
            (window.optimizer_widget.opt_ft.currentIndex() + 1)
            % window.optimizer_widget.opt_ft.count()
        ),
        lambda: window.optimizer_widget.opt_p.setValue(
            window.optimizer_widget.opt_p.value() + 0.5
        ),
        lambda: window.optimizer_widget.opt_analysis.setCurrentText("Nonlinear"),
    ]
    for i, change in enumerate(changes):
        combo.setCurrentIndex(1)
        window._on_preset_selected()
        preset_name = combo.currentText()
        assert preset_name != "Select a preset..."
        change()
        assert combo.currentText() == "Select a preset...", (
            f"Optimizer change #{i} did not deselect the preset"
        )
    window.close()


def test_analysis_and_load_factor_round_trip(qt_app):
    """The non-linear analysis settings must survive gather -> apply -> gather,
    and a linear run must not carry a load factor."""
    window = MainWindow()
    # The default preset is non-linear: start from its linear counterpart.
    params = window._gather_parameters()
    params["Optimizer"].pop("analysis", None)
    params["Optimizer"].pop("load_factor", None)
    window._apply_parameters(params)
    params = window._gather_parameters()
    assert params["Optimizer"]["analysis"] == "Linear"
    assert "load_factor" not in params["Optimizer"]
    assert not window.optimizer_widget.opt_load_factor.isEnabled()

    params["Optimizer"]["analysis"] = "Nonlinear"
    params["Optimizer"]["load_factor"] = 7.5
    window._apply_parameters(params)

    assert window.optimizer_widget.opt_load_factor.isEnabled()
    gathered = window._gather_parameters()["Optimizer"]
    assert gathered["analysis"] == "Nonlinear"
    assert gathered["load_factor"] == 7.5

    # A preset without the keys (written before v5) resets both widgets.
    del params["Optimizer"]["analysis"], params["Optimizer"]["load_factor"]
    window._apply_parameters(params)
    assert window._gather_parameters()["Optimizer"]["analysis"] == "Linear"
    assert window.optimizer_widget.opt_load_factor.value() == 1.0
    window.close()


def test_every_optimizer_widget_is_wired(qt_app):
    """Every optimizer parameter widget is connected to on_parameter_changed
    (the connections are made in a loop over parameter_widgets())."""
    window = MainWindow()
    for widget in window.optimizer_widget.parameter_widgets():
        signal = (
            "2currentIndexChanged(int)"
            if hasattr(widget, "currentIndexChanged")
            else "2valueChanged(double)"
            if hasattr(widget, "decimals")
            else "2valueChanged(int)"
        )
        assert widget.receivers(signal) >= 1, widget
    window.close()


def test_region_material_state_survives_a_preset_round_trip(qt_app):
    """Loading a preset must keep the material assigned to each region.

    Regression: the state used to be read from the combo widget instead of the
    preset, so every "Material N" region silently became "Void".
    """
    import copy

    window = MainWindow()
    params = copy.deepcopy(p_base_2d)
    params["Regions"] = {
        "rshape": ["\u25a1", "\u25ef"],
        "rstate": ["Material 1", "Void"],
        "rradius": [5, 4],
        "rx": [30, 40],
        "ry": [20, 20],
        "rz": [0, 0],
    }
    window._apply_parameters(params)
    gathered = window._gather_parameters()
    assert gathered["Regions"]["rstate"] == ["Material 1", "Void"]
    window.close()


def test_3d_region_preview_matches_the_solver(qt_app):
    """The GUI region preview must mark the same elements as the FEM core."""
    import copy

    from topoptcomec.core import preset_format
    from topoptcomec.core.fem import FEM
    from topoptcomec.core.grid import StructuredGrid

    window = MainWindow()
    params = copy.deepcopy(p_base_2d)
    params["Dimensions"] = {"nelxyz": [12, 10, 8], "volfrac": 0.3}
    params["Forces"]["fix"] = [6, 6]
    params["Forces"]["fiy"] = [5, 5]
    params["Forces"]["fox"] = [6]
    params["Forces"]["foy"] = [9]
    params["Supports"]["sx"] = [0, 12]
    params["Supports"]["sy"] = [5, 5]
    params["Supports"]["sz"] = [0, 0]
    for state, shape in (("Material 1", "\u25a1"), ("Void", "\u25ef")):
        params["Regions"] = {
            "rshape": [shape],
            "rstate": [state],
            "rradius": [3],
            "rx": [4],
            "ry": [7],
            "rz": [5],
        }
        window._apply_parameters(params)
        window.last_params = window._gather_parameters()
        nelx, nely, nelz = window.last_params["Dimensions"]["nelxyz"]
        window.xPhys = np.full(nelx * nely * nelz, 0.5)
        window._apply_regions(nelx, nely, nelz, True)

        fem = FEM(StructuredGrid(nelx, nely, nelz))
        expected = fem.apply_regions(
            np.full(fem.nel, 0.5),
            preset_format.parse_regions(window.last_params["Regions"]),
        )
        np.testing.assert_array_equal(window.xPhys, expected)
    window.close()


def test_deformed_force_arrows_follow_the_node_displacement_in_3d():
    """Arrow start = node + u (x, z) and node - u (y, displayed downwards)."""
    from types import SimpleNamespace

    from topoptcomec.core.grid import StructuredGrid
    from topoptcomec.gui.plotting import PlottingMixin

    nelx, nely, nelz = 4, 3, 2
    grid = StructuredGrid(nelx, nely, nelz)
    u = np.arange(grid.ndof, dtype=float) * 1e-3

    def spin(value):
        return SimpleNamespace(value=lambda: value)

    def combo(text):
        return SimpleNamespace(currentText=lambda: text)

    force = {
        "fix": spin(3),
        "fiy": spin(2),
        "fiz": spin(1),
        "fidir": combo("X:\u2192"),
    }
    captured = {}
    host = SimpleNamespace(
        forces_widget=SimpleNamespace(inputs=[force]),
        displacement_widget=SimpleNamespace(mov_disp=spin(1.0)),
        u=u,
        _arrow_vectors=lambda dirs, length, is_3d: PlottingMixin._arrow_vectors(
            None, dirs, length, is_3d
        ),
        _add_arrows=lambda starts, vectors, color, length: captured.setdefault(
            color, starts
        ),
    )
    PlottingMixin._plot_deformed_forces(host, True, {"nelxyz": [nelx, nely, nelz]}, 1.0)

    node = grid.node_index(3, 2, 1)
    expected = [3 + u[3 * node], 2 - u[3 * node + 1], 1 + u[3 * node + 2]]
    np.testing.assert_allclose(captured["red"][0], expected)


def test_close_event_stops_and_joins_running_worker(qt_app):
    """Closing during a run must not destroy a live QThread (SIGABRT)."""
    from unittest.mock import MagicMock

    window = MainWindow()
    worker = MagicMock()
    worker.wait.return_value = True
    window.worker = worker

    window.close()

    worker.request_stop.assert_called_once()
    worker.wait.assert_called_once()
    assert window.worker is None


def test_preset_selection_does_not_block_on_running_worker(qt_app):
    """Selecting a preset during a run must not wait() on the GUI thread."""
    from unittest.mock import MagicMock

    window = MainWindow()
    previous = window._applied_preset_name
    worker = MagicMock()
    window.worker = worker
    window.preset.presets_combo.setCurrentText("BeeSting_3D")

    with patch.object(window, "_is_worker_running", return_value=True):
        window._on_preset_selected()

    worker.wait.assert_not_called()
    assert window.preset.presets_combo.currentText() == previous
    window.worker = None
    window.close()


def test_preset_selection_loads_cached_result_once(qt_app, tmp_path, monkeypatch):
    """Selecting a preset reads and displays its cached result exactly once."""
    from topoptcomec import result_cache

    monkeypatch.chdir(tmp_path)
    window = MainWindow()
    name = window.preset.presets_combo.currentText()
    nelxyz = window.last_params["Dimensions"]["nelxyz"]
    result_cache.save_density_cache(
        result_cache.cache_path("results", name),
        np.full(result_cache.nel_of(nelxyz), 0.3),
        np.zeros(result_cache.ndof_of(nelxyz)),
        window._normalized_params(window.last_params),
        nelxyz,
        converged=True,
    )
    window.preset.presets_combo.setCurrentIndex(0)
    window._on_preset_selected()
    window.preset.presets_combo.setCurrentText(name)

    load = result_cache.load_density_cache
    with (
        patch.object(result_cache, "load_density_cache", side_effect=load) as spy,
        patch.object(MainWindow, "replot") as replot,
    ):
        window._on_preset_selected()

    assert spy.call_count == 1
    assert replot.call_count == 1
    assert window.xPhys_valid
    assert window.status_bar.currentMessage() == f"Loaded cached result for {name}."
    window.close()


def test_headless_window_skips_interactive_tools(qt_app):
    """Headless render windows have no interactor; setup and camera must work."""
    window = MainWindow()
    window.plotter.iren = None

    window._interactive_tools_setup = False
    window._setup_interactive_overlay_tools()

    for is_3d, dims in ((False, (10, 10, 0)), (True, (10, 10, 10))):
        window._camera_mode = None
        window._camera_dims = None
        window._update_camera(is_3d, dims)

    window.close()


def test_removing_a_material_reinitializes_the_density_field(
    qt_app, tmp_path, monkeypatch
):
    """Deleting a material must drop the multi-material preview field.

    Regression: after editing a percentage (which rebuilds a 2-material
    preview), removing material 2 kept the (2, nel) field and the replot
    indexed a color input that no longer existed.
    """
    from topoptcomec import result_cache

    monkeypatch.setattr(
        result_cache,
        "cache_path",
        lambda base_dir, name: tmp_path / name / f"{name}_density_field.npz",
    )
    window = MainWindow()
    combo = window.preset.presets_combo
    index = next(
        (
            i
            for i in range(combo.count())
            if len(
                window.presets.get(combo.itemText(i), {})
                .get("Materials", {})
                .get("E", [])
            )
            == 2
            and window.presets[combo.itemText(i)]["Dimensions"]["nelxyz"][2] == 0
        ),
        -1,
    )
    if index == -1:
        window.close()
        pytest.skip("No 2D multi-material preset available")
    combo.setCurrentIndex(index)
    combo.activated.emit(index)

    materials = window.materials_widget
    percent = materials.inputs[1]["percent"]
    percent.setValue(percent.value() + 5)
    assert window.xPhys is not None and window.xPhys.ndim == 2

    materials.remove_material(1)

    assert len(materials.inputs) == 1
    assert window.xPhys is not None and window.xPhys.ndim == 1
    window.replot()  # must not index the removed material's color
    window.close()


def test_from_current_result_disabling_and_scaling(qt_app):
    """Test the disabling of 'From current result' and scaling behavior."""
    window = MainWindow()

    # 1. When last_successful_xPhys is None, option should be disabled
    window.last_successful_xPhys = None
    window.update_mat_init_type_state()
    assert window.last_successful_xPhys is None
    combo = window.materials_widget.mat_init_type
    assert not combo.model().item(3).isEnabled()

    # 2. Set last_successful_xPhys, option should be enabled
    params = window._gather_parameters()
    nx, ny, nz = params["Dimensions"]["nelxyz"]
    nel = nx * ny * (nz if nz > 0 else 1)
    dummy_x = np.ones(nel) * 0.5
    window.last_successful_xPhys = dummy_x
    window.update_mat_init_type_state()
    assert combo.model().item(3).isEnabled()

    # 3. Change dimensions while "From current result" is selected (index 3)
    combo.setCurrentIndex(3)
    # Change nx to 30
    window.dim_widget.nx.setValue(30)
    qt_app.processEvents()
    # The last_successful_xPhys should be scaled to size 30 * ny
    expected_size = 30 * ny * (nz if nz > 0 else 1)
    assert window.last_successful_xPhys.size == expected_size

    # 4. Change initialization option to "From current result" when size mismatches
    # First change dimensions to 10x10 while option is NOT "From current result" (index 0)
    combo.setCurrentIndex(0)
    window.dim_widget.nx.setValue(10)
    window.dim_widget.ny.setValue(10)
    qt_app.processEvents()
    # At this point, last_successful_xPhys size is still expected_size since option was index 0
    assert window.last_successful_xPhys.size == expected_size

    # Now change option to "From current result" (index 3)
    combo.setCurrentIndex(3)
    qt_app.processEvents()
    # It must have been scaled to the new dimensions 10x10 = 100
    assert window.last_successful_xPhys.size == 100

    # 5. Test starting a new optimization leaves last_successful_xPhys intact
    with patch("topoptcomec.gui.main_window.OptimizerWorker") as mock_worker:
        window._run_optimization()
        # last_successful_xPhys should not be reset to None
        assert window.last_successful_xPhys is not None
        assert combo.model().item(3).isEnabled()

        # Verify the worker was initialized with correct params
        called_args = mock_worker.call_args[0]
        worker_params = called_args[0]
        assert worker_params["Materials"]["init_type"] == 3
        assert worker_params["current_xPhys"] is not None

    # 6. Test reset when changing preset
    window.last_successful_xPhys = dummy_x
    window.update_mat_init_type_state()
    assert combo.model().item(3).isEnabled()
    # Trigger preset change
    window._on_preset_selected()
    assert window.last_successful_xPhys is None
    assert not combo.model().item(3).isEnabled()
    window.close()
