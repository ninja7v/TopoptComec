# topoptcomec/ui/main_window.py
# MIT License - Copyright (c) 2025-2026 Luc Prevost
# Main window for the TopoptComec application using PySide6.

import math
import os

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import Qt, QThread, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from topoptcomec import exporters, result_cache
from topoptcomec.core.analyzers import measure_performance
from topoptcomec.core.displacements import combine_load_case_displacements
from topoptcomec.parameter_check import ParameterCheck
from topoptcomec.presets_io import (
    load_preset_layers,
    resolve_presets_file,
    save_user_presets,
    validate_preset_name,
    validate_preset_structure,
)
from topoptcomec.time_estimation import RunTimer, TimeEstimation
from topoptcomec.update import UpdateCheck, UpdatePlan, UpdateResult

from .icons import icons
from .parameter_manager import ParameterManagerMixin
from .plotting import LAYER_MATERIAL, PlottingMixin
from .themes import DARK_THEME_STYLESHEET, LIGHT_THEME_STYLESHEET
from .widgets import (
    AnalysisWidget,
    CollapsibleSection,
    DimensionsWidget,
    DisplacementWidget,
    FooterWidget,
    ForcesWidget,
    HeaderWidget,
    MaterialsWidget,
    OptimizerWidget,
    PresetWidget,
    RegionsWidget,
    SupportWidget,
)
from .workers import (
    AnalysisWorker,
    DisplacementWorker,
    OptimizerWorker,
    UpdateCheckWorker,
    UpdateInstallWorker,
)

# Type aliases
FloatArray = npt.NDArray[np.float64]


class MainWindow(QMainWindow, PlottingMixin, ParameterManagerMixin):
    def __init__(self) -> None:
        """Initialize the main window, set up the UI, and connect signals."""
        super().__init__()
        self.setWindowTitle(
            "TopoptComec - Topology Optimization for Compliant Mechanisms"
        )
        self.setGeometry(100, 100, 1280, 720)

        self.xPhys: FloatArray = None
        self.u: FloatArray = None
        self._run_timer = RunTimer(0)  # replaced at the start of each run
        self.xPhys_valid: bool = False
        self.last_successful_xPhys: FloatArray = (
            None  # Used for initialization from current result
        )
        self.last_params: dict = {}
        self.current_theme: str = "dark"
        self.loss_history: list[tuple[int, float]] = []
        #: Frame images saved by the current run, assembled into a GIF at its end.
        self._saved_frames: list[str] = []
        #: Last density change reported by the optimizer (for the convergence
        #: warning when the iteration limit is reached).
        self._last_change: float = 1.0
        self.worker: AnalysisWorker | DisplacementWorker | OptimizerWorker | None = None
        self.update_check_worker: UpdateCheckWorker | None = None
        self.update_install_worker: UpdateInstallWorker | None = None
        self._last_update_check: UpdateCheck | None = None

        self._set_theme(self.current_theme)

        self.presets: dict = {}
        #: Preset currently applied to the widgets (used to revert a rejected
        #: switch while a computation is running).
        self._applied_preset_name: str = "Select a preset..."
        #: Presets that are not owned by the user (built-in and ./presets.json).
        self._builtin_presets: dict = {}
        # Presets saved in the GUI go to the per-user file only, so the source
        # checkout and the installed package are never modified.
        self.presets_file: str = str(resolve_presets_file(writable=True))

        self.main_widget: QWidget = QWidget()
        self.setCentralWidget(self.main_widget)
        self.main_layout: QHBoxLayout = QHBoxLayout(self.main_widget)

        self.splitter: QSplitter = QSplitter(Qt.Horizontal)
        self.main_layout.addWidget(self.splitter)

        self.plot_frame: QFrame = QFrame()
        plot_layout: QVBoxLayout = QVBoxLayout(self.plot_frame)
        self.plotter: QtInteractor = QtInteractor(self.plot_frame)
        self.plotter.set_background("white")
        plot_layout.addWidget(self.plotter.interactor)
        self._init_plotting_state()
        self.splitter.addWidget(self.plot_frame)

        self.is_displaying_deformation: bool = False
        self.last_displayed_frame_data: FloatArray = None

        self._create_control_panel()
        self.update_mat_init_type_state()
        self.splitter.addWidget(self.control_panel_frame)
        self.splitter.setSizes([800, 480])

        self.status_bar: QStatusBar = self.statusBar()
        self.progress_bar: QProgressBar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)

        # Wire up interactive overlay repositioning
        # (2D: pick with 'p', move with arrow keys, deselect with Esc).
        self._setup_interactive_overlay_tools()

        self._load_presets()

        default_preset_name: str = "ForceInverter_2D"
        if default_preset_name in self.presets:
            self.preset.presets_combo.setCurrentText(default_preset_name)
            self._on_preset_selected()  # This applies the preset and replots
        else:
            # Fallback in case the default preset isn't found
            print(f"Warning: Default preset '{default_preset_name}' not found.")
            self.last_params: dict = self._gather_parameters()
            self.replot()

    #################
    # CONTROL PANEL #
    #################

    def _create_control_panel(self) -> None:
        """Creates the right-hand side control panel with all settings."""
        self.control_panel_frame = QFrame()
        # Must be big enough to accomodate the widest section + the right scrollbar
        # so that no horizontal scrollbar appears at the bottom of the panel.
        self.control_panel_frame.setFixedWidth(340)
        panel_layout = QVBoxLayout(self.control_panel_frame)
        panel_layout.setContentsMargins(4, 4, 4, 4)
        panel_layout.setSpacing(4)

        # Header
        self.header = self._create_header()
        panel_layout.addWidget(self.header)

        # Preset
        self.preset = self._create_preset_section()
        panel_layout.addWidget(self.preset)

        # Parameters sections
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_widget = QWidget()
        self.sections_layout = QVBoxLayout(scroll_widget)
        self.sections_layout.setAlignment(Qt.AlignTop)
        self.sections_layout.setContentsMargins(2, 2, 2, 2)
        self.sections_layout.setSpacing(4)
        scroll_widget.setLayout(self.sections_layout)
        scroll_area.setWidget(scroll_widget)
        panel_layout.addWidget(scroll_area)

        self.sections = {}
        self.sections["Dimensions"] = self._create_Dimensions_section()
        self.sections["Regions"] = self._create_regions_section()
        self.sections["Forces"] = self._create_forces_section()
        self.sections["Supports"] = self._create_supports_section()
        self.sections["Materials"] = self._create_materials_section()
        self.sections["Optimizer"] = self._create_optimizer_section()
        self.sections["Analysis"] = self._create_analysis_section()
        self.sections["Displacement"] = self._create_displacement_section()

        for section in self.sections.values():
            self.sections_layout.addWidget(section)

        # Footer
        self.footer = self._create_footer()
        panel_layout.addWidget(self.footer)

    ############
    # SECTIONS #
    ############

    def _create_header(self) -> HeaderWidget:
        """Creates the header widget and connects its signals."""
        header_widget = HeaderWidget()

        # Connect the signals from the widget's public buttons to MainWindow's handlers
        header_widget.title_label.clicked.connect(self._open_github_link)
        header_widget.help_button.clicked.connect(self._open_wiki_link)
        header_widget.issue_button.clicked.connect(self._open_issue_link)
        header_widget.update_button.clicked.connect(self._check_for_updates)
        header_widget.theme_button.clicked.connect(self._toggle_theme)

        return header_widget

    def _create_preset_section(self) -> PresetWidget:
        """Creates the preset widget and connects its signals."""
        preset_widget = PresetWidget()
        preset_widget.presets_combo.activated.connect(self._on_preset_selected)
        preset_widget.save_preset_button.clicked.connect(self._save_new_preset)
        preset_widget.delete_preset_button.clicked.connect(self._delete_selected_preset)
        return preset_widget

    def _create_Dimensions_section(self) -> CollapsibleSection:
        """Creates the first section for Dimensions and volume fraction."""
        self.dim_widget = DimensionsWidget()
        section = CollapsibleSection("🔲 Dimensions", self.dim_widget)
        section.set_visibility_toggle(True)
        section.visibility_button.toggled.connect(self._on_visibility_toggled)
        self.dim_widget.nx.valueChanged.connect(self.on_parameter_changed)
        self.dim_widget.ny.valueChanged.connect(self.on_parameter_changed)
        self.dim_widget.nz.valueChanged.connect(self.on_parameter_changed)
        self.dim_widget.volfrac.valueChanged.connect(self.on_parameter_changed)
        self.dim_widget.scale_button.clicked.connect(self._scale_parameters)
        for button in self.dim_widget.flip_buttons.values():
            button.clicked.connect(self._on_flip_button_clicked)
        self.dim_widget.nx.valueChanged.connect(self._update_position_ranges)
        self.dim_widget.ny.valueChanged.connect(self._update_position_ranges)
        self.dim_widget.nz.valueChanged.connect(self._update_position_ranges)
        return section

    def _create_regions_section(self) -> CollapsibleSection:
        """Creates the second section for regions parameters."""
        self.regions_widget = RegionsWidget()
        section = CollapsibleSection("⚫ Regions", self.regions_widget)
        section.set_visibility_toggle(True)
        section.visibility_button.toggled.connect(self._on_visibility_toggled)
        self.regions_widget.add_btn.clicked.connect(self._connect_region_signals)
        self.regions_widget.add_btn.clicked.connect(self._update_position_ranges)
        self.regions_widget.nbRegionsChanged.connect(self.on_parameter_changed)
        return section

    def _create_forces_section(self) -> CollapsibleSection:
        """Creates the third section for forces parameters."""
        self.forces_widget = ForcesWidget()
        section = CollapsibleSection("➡️ Forces", self.forces_widget)
        section.set_visibility_toggle(True)
        section.visibility_button.toggled.connect(self._on_visibility_toggled)

        self.forces_widget.add_if_btn.clicked.connect(self._connect_forces_signals)
        self.forces_widget.add_of_btn.clicked.connect(self._connect_forces_signals)
        self.forces_widget.add_if_btn.clicked.connect(self._update_position_ranges)
        self.forces_widget.add_of_btn.clicked.connect(self._update_position_ranges)
        self.forces_widget.nbForcesChanged.connect(self.on_parameter_changed)
        self._connect_forces_signals()

        return section

    def _create_supports_section(self) -> CollapsibleSection:
        """Creates the fourth section for supports parameters."""
        self.supports_widget = SupportWidget()
        section = CollapsibleSection("🔺 Supports", self.supports_widget)
        section.set_visibility_toggle(True)
        section.visibility_button.toggled.connect(self._on_visibility_toggled)
        self.supports_widget.add_btn.clicked.connect(self._connect_support_signals)
        self.supports_widget.add_btn.clicked.connect(self._update_position_ranges)
        self.supports_widget.nbSupportsChanged.connect(self.on_parameter_changed)

        return section

    def _create_materials_section(self) -> CollapsibleSection:
        """Creates the fifth section for material properties."""
        self.materials_widget = MaterialsWidget()
        section = CollapsibleSection("🧱 Materials", self.materials_widget)
        section.set_visibility_toggle(True)
        section.visibility_button.toggled.connect(self._on_visibility_toggled)
        self.materials_widget.add_btn.clicked.connect(self._connect_material_signals)
        self.materials_widget.nbMaterialsChanged.connect(self.on_parameter_changed)
        self.materials_widget.nbMaterialsChanged.connect(self._update_region_materials)
        self.materials_widget.mat_init_type.currentIndexChanged.connect(
            self.on_parameter_changed
        )
        # Sync the region widget colors now that materials exist
        self._update_region_materials()
        return section

    def _update_region_materials(self) -> None:
        """Push the current material colors into the regions widget combos."""
        if not hasattr(self, "regions_widget"):
            return
        colors = [mw["color"].get_color() for mw in self.materials_widget.inputs]
        self.regions_widget.set_materials(colors)

    def _connect_material_signals(self) -> None:
        """Connect on_parameter_changed signals to all current material widgets.

        Each widget is connected at most once; the ``_signals_connected``
        flag on the widget dict prevents duplicate connections when this
        method is called again (e.g. when applying a preset or adding a
        row). New rows get connected; existing rows are skipped; removed
        rows are garbage-collected along with their connections.
        """
        for mw in self.materials_widget.inputs:
            if mw.get("_signals_connected"):
                continue
            mw["color"].colorChanged.connect(self._update_region_materials)
            mw["color"].colorChanged.connect(self._on_material_color_changed)
            mw["E"].valueChanged.connect(self.on_parameter_changed)
            mw["nu"].valueChanged.connect(self.on_parameter_changed)
            mw["percent"].valueChanged.connect(self.on_parameter_changed)
            mw["_signals_connected"] = True

    def _on_material_color_changed(self) -> None:
        """Refresh only the material layer when a material color changes.

        Connected to the ``ColorButton.colorChanged`` signal in place of a
        full :meth:`replot`: only the material colors need to be recomputed,
        so the expensive ``plotter.clear()`` + pipeline rebuild is skipped.
        Falls back to :meth:`replot` when a deformation view is active
        (handled inside :meth:`replot_partial`).
        """
        self.replot_partial("material")

    def _create_optimizer_section(self) -> CollapsibleSection:
        """Creates the sixth section for optimization parameters."""
        self.optimizer_widget = OptimizerWidget()
        section = CollapsibleSection("💻 Optimizer", self.optimizer_widget)
        for widget in self.optimizer_widget.parameter_widgets():
            changed = (
                widget.currentIndexChanged
                if isinstance(widget, QComboBox)
                else widget.valueChanged
            )
            changed.connect(self.on_parameter_changed)
        return section

    def _create_analysis_section(self) -> CollapsibleSection:
        """Creates the seventh section for analysis parameters."""
        self.analysis_widget = AnalysisWidget()
        section = CollapsibleSection("🔍 Analysis", self.analysis_widget)
        section.visibility_button.toggled.connect(self._on_visibility_toggled)
        self.analysis_widget.stop_analysis_button.clicked.connect(self._stop_analysis)
        self.analysis_widget.run_analysis_button.setEnabled(
            False
        )  # Disabled until a result is ready
        self.analysis_widget.run_analysis_button.clicked.connect(self._run_analysis)
        self.analysis_widget.stress_map_cb.toggled.connect(self._on_stress_map_toggled)
        self.analysis_widget.stop_analysis_button.clicked.connect(self._stop_analysis)
        return section

    def _create_displacement_section(self) -> CollapsibleSection:
        """Creates the seventh section for displacement animation parameters."""
        self.displacement_widget = DisplacementWidget()
        section = CollapsibleSection("↔️ Displacement", self.displacement_widget)
        section.set_visibility_toggle(True)
        section.visibility_button.toggled.connect(self._on_visibility_toggled)
        section.visibility_button.setEnabled(False)  # Disabled until a result is ready
        self.displacement_widget.run_disp_button.setEnabled(
            False
        )  # Disabled until a result is ready
        section.visibility_button.setToolTip(
            "Preview displacement vectors on the main plot"
        )
        section.visibility_button.setChecked(False)

        section.visibility_button.toggled.connect(self.replot)
        self.displacement_widget.run_disp_button.clicked.connect(self._run_displacement)
        self.displacement_widget.stop_disp_button.clicked.connect(
            self._stop_displacement
        )
        self.displacement_widget.reset_disp_button.clicked.connect(
            self._reset_displacement_view
        )
        self.displacement_widget.mov_disp.valueChanged.connect(
            self._on_displacement_preview_changed
        )
        return section

    def _on_visibility_toggled(self, checked: bool) -> None:
        """
        Handles the toggling of any visibility button.

        Parameters
        ----------
        checked : bool
            The new checked state of the visibility button that was toggled.
        """
        button = self.sender()  # method gives the specific button that was clicked.
        if not button:
            return

        if checked:
            button.setIcon(icons._get("eye_open"))
            button.setToolTip("Element is visible. Click to hide.")
        else:
            button.setIcon(icons._get("eye_closed"))
            button.setToolTip("Element is hidden. Click to show.")

        self.replot()

    def _create_footer(self) -> FooterWidget:
        """Creates the footer widget and connects its signals."""
        footer_widget = FooterWidget()
        footer_widget.create_button.clicked.connect(self._run_optimization)
        footer_widget.stop_button.clicked.connect(self._stop_optimization)
        footer_widget.binarize_button.clicked.connect(self._on_binarize_clicked)
        footer_widget.save_png_action.triggered.connect(self._save_as_png)
        footer_widget.save_vti_action.triggered.connect(self._save_as_vti)
        footer_widget.save_stl_action.triggered.connect(self._save_as_stl)
        footer_widget.save_3mf_action.triggered.connect(self._save_as_3mf)
        return footer_widget

    ################
    # OPTIMIZATION #
    ################

    def _finalize_worker(self) -> None:
        """Block until the current worker thread has fully exited, then drop it.

        Signal handlers (``resultsReady``, ``error``, etc.) run in the main
        thread while the worker thread is still inside ``run()``.  Setting
        ``self.worker = None`` immediately would let Python garbage-collect the
        ``QThread`` object before it has finished its internal cleanup, causing
        ``QThread: Destroyed while thread is still running``.  Calling
        ``wait()`` guarantees the thread has fully stopped first.
        """
        if self.worker is not None:
            self.worker.wait()
            self.worker = None

    def _run_optimization(self) -> None:
        """
        Start the optimization process using the current UI parameters.

        This method validates parameters, prepares the UI (progress bar,
        disabling controls), and starts an `OptimizerWorker` thread. Live
        updates are received via connected signals which update the plot and
        progress indicators.
        """
        if self.worker is not None:
            QMessageBox.warning(
                self,
                "Analysis Warning",
                "A worker is already running.",
            )
            return
        error = ParameterCheck(self.last_successful_xPhys).validate(self.last_params)
        if error:
            QMessageBox.critical(self, "Input Error", error)
            return

        self.xPhys_valid = False
        self.analysis_widget.reset_results()

        if self.is_displaying_deformation or self.last_displayed_frame_data is not None:
            self._reset_displacement_view()

        # Stop animation
        self.footer.stop_create_button_effect()

        # This creates the gray box that will be updated live
        self.replot()
        QApplication.processEvents()  # Force the UI to draw the initial state

        self.preset.setEnabled(False)
        self.footer.create_button.setEnabled(False)
        self.footer.create_button.hide()
        self.footer.stop_button.setText(" Stop")
        self.footer.stop_button.setEnabled(True)
        self.footer.stop_button.show()
        self.footer.binarize_button.setEnabled(False)
        self.footer.save_button.setEnabled(False)
        self.analysis_widget.run_analysis_button.setEnabled(False)
        self.displacement_widget.run_disp_button.setEnabled(False)
        self.sections["Displacement"].visibility_button.setEnabled(False)
        self.status_bar.showMessage("Starting optimization...")
        self.progress_bar.setRange(0, self.last_params["Optimizer"]["n_it"])
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)

        self.last_params = self._gather_parameters()
        self.last_params["current_xPhys"] = getattr(self, "last_successful_xPhys", None)
        self.loss_history = []
        self._saved_frames = []
        self._run_timer = RunTimer(self.last_params["Optimizer"]["n_it"])
        self.worker = OptimizerWorker(self.last_params)
        self.worker.progress.connect(self._update_optimization_progress)
        self.worker.frameReady.connect(self._update_optimization_plot)
        self.worker.resultsReady.connect(self._handle_optimization_results)
        self.worker.error.connect(self._handle_optimization_error)
        self.worker.start()

    def _stop_optimization(self) -> None:
        """Requests the running optimizer worker to stop."""
        if self.worker:
            self.status_bar.showMessage("Stopping optimization...")
            self.footer.stop_button.setText("Stopping...")
            self.footer.stop_button.setEnabled(False)  # Prevent multiple clicks
            self.worker.request_stop()

    def _update_optimization_progress(
        self, iteration: int, objective: float, change: float
    ) -> None:
        """
        Updates the progress bar and status message during optimization.

        Parameters
        ----------
        iteration : int
            Current iteration number of the optimizer.
        objective : float
            Current objective function value.
        change : float
            Current change in design variables (smaller than max density change).
        """
        self.progress_bar.setValue(iteration)
        self._last_change = change
        message = f"It: {iteration}, Obj: {objective:.4f}, Change: {change:.4f}"
        time_left = self._run_timer.update(iteration)
        if time_left:
            message += f" - {time_left}"
        self.status_bar.showMessage(message)
        if iteration > 0:
            if self.loss_history and self.loss_history[-1][0] == iteration:
                self.loss_history[-1] = (iteration, objective)
            else:
                self.loss_history.append((iteration, objective))

    def _update_optimization_plot(self, xPhys_frame: np.ndarray) -> None:
        """
        Update the main plot with an intermediate optimizer frame.

        Parameters
        ----------
        xPhys_frame : np.ndarray
            Flattened density frame produced by the optimizer. For
            multi-material problems the array may be 2D (n_mat, nel).
        """
        if not self.last_params:
            return

        _nelx, _nely, nelz = self.last_params["Dimensions"]["nelxyz"]
        is_3d = nelz > 0

        # _plot_material updates the existing 2D grid in place when possible
        self._plot_material(is_3d=is_3d, xPhys_data=xPhys_frame)
        self._render()

        if self.optimizer_widget.save_frames_cb.isChecked():
            self._save_frame("creation")

    def _save_frame(self, stage: str) -> None:
        """Save the current view as a frame of ``stage`` when a preset is selected."""
        preset_name = self.preset.presets_combo.currentText()
        if not preset_name or preset_name == "Select a preset...":
            return
        folder = os.path.join("results", preset_name, f"{preset_name}_{stage}")
        os.makedirs(folder, exist_ok=True)
        iteration = self.progress_bar.value()
        filename = os.path.join(folder, f"{preset_name}_{stage}_{iteration}.png")
        self._save_screenshot(filename)
        if filename not in self._saved_frames:  # the final design is re-emitted
            self._saved_frames.append(filename)

    def _save_animation(self, back_and_forth: bool = False) -> None:
        """Assemble the frames of the finished run into a GIF next to their folder."""
        frames, self._saved_frames = self._saved_frames, []
        if len(frames) < 2:
            return
        filename = f"{os.path.dirname(frames[0])}.gif"
        success, error = exporters.save_as_gif(frames, filename, back_and_forth)
        self.status_bar.showMessage(
            f"Animation saved to {filename}"
            if success
            else f"Could not save the animation: {error}",
            5000,
        )

    def _handle_optimization_results(
        self, result: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """
        Finalize the UI after optimization completes and cache results.

        Parameters
        ----------
        result : tuple
            Tuple `(xPhys, u)` where `xPhys` is the density field and `u` is
            the displacement vector returned by the optimizer. If a preset
            is selected the result is saved to `results/<preset>/...`.
        """
        self.xPhys, u = result
        self.u = combine_load_case_displacements(u)
        self.last_successful_xPhys = (
            self.xPhys.copy() if self.xPhys is not None else None
        )
        self.update_mat_init_type_state()
        self.last_displayed_frame_data = None
        ran_now = self.worker is not None
        stopped = ran_now and bool(getattr(self.worker, "stop_requested", False))
        self._finalize_worker()
        self.status_bar.showMessage(
            "Optimization stopped." if stopped else "Optimization finished.", 5000
        )
        if ran_now:
            # Saving frames slows the run down: it would spoil the estimates.
            if not stopped and not self.optimizer_widget.save_frames_cb.isChecked():
                TimeEstimation(self.last_params).learn(
                    self._run_timer.elapsed, self._run_timer.iterations
                )
                self._update_time_estimate()
            self._save_animation()
        self.preset.setEnabled(True)
        self.footer.stop_button.hide()
        self.footer.create_button.show()
        self.progress_bar.setVisible(False)
        self.footer.create_button.setEnabled(True)
        self.footer.stop_create_button_effect()

        # Validate convergence (finite field, density > 1%)
        if not result_cache.has_structure(self.xPhys):
            self.xPhys_valid = False
            QMessageBox.warning(
                self,
                "Optimization Warning",
                "No valid structure was found. Please adjust your parameters and try again.",
            )
            self.footer.binarize_button.setEnabled(False)
            self.footer.save_button.setEnabled(False)
            self.analysis_widget.run_analysis_button.setEnabled(False)
            self.displacement_widget.run_disp_button.setEnabled(False)
            self.sections["Displacement"].visibility_button.setEnabled(False)
        else:
            self.xPhys_valid = True
            self.footer.binarize_button.setEnabled(True)
            self.footer.save_button.setEnabled(True)
            self.analysis_widget.run_analysis_button.setEnabled(True)
            self.displacement_widget.run_disp_button.setEnabled(True)
            self.sections["Displacement"].visibility_button.setEnabled(True)

        preset_name = self.preset.presets_combo.currentText()
        # Cache only complete runs of a known preset: a stopped run is a
        # partial design and must not be reloaded later as the preset result.
        if ran_now and not stopped and self.xPhys_valid and preset_name in self.presets:
            # Detect if running from pytest and use tests/ instead of results/
            is_pytest = os.environ.get("PYTEST_CURRENT_TEST") is not None
            base_dir = "tests" if is_pytest else "results"
            cache_file = result_cache.cache_path(base_dir, preset_name)
            try:
                result_cache.save_density_cache(
                    cache_file,
                    self.xPhys,
                    self.u,
                    self.last_params,
                    self.last_params["Dimensions"]["nelxyz"],
                    converged=self._last_change <= 0.01,
                )
            except Exception as e:  # noqa: BLE001
                print(f"Failed to save cache: {e}")

            if self.loss_history:
                success, error = exporters.save_loss(
                    self.loss_history, base_dir, preset_name
                )
                if not success:
                    print(f"Failed to save loss function CSV: {error}")

        if ran_now and not stopped and self._last_change > 0.01:
            # Non-blocking: the shipped presets intentionally use a short
            # iteration budget, so a modal dialog would appear on every run.
            self.status_bar.showMessage(
                f"Iteration limit ({self.last_params['Optimizer']['n_it']}) "
                f"reached before convergence (last change "
                f"{self._last_change:.3f} > 0.010): increase the iteration "
                "count for a converged design.",
                15000,
            )

        self.replot()

    def _handle_optimization_error(self, error_msg: str) -> None:
        """
        Handles any errors that occur during optimization.

        Parameters
        ----------
        error_msg : str
            Message describing the error that occurred.
        """
        self._finalize_worker()
        self.status_bar.showMessage("Optimization failed.", 5000)
        self.preset.setEnabled(True)
        self.footer.stop_button.hide()
        self.footer.create_button.show()
        self.progress_bar.setVisible(False)
        self.footer.create_button.setEnabled(True)
        self.footer.binarize_button.setEnabled(False)
        self.footer.save_button.setEnabled(False)
        self.analysis_widget.run_analysis_button.setEnabled(False)
        self.displacement_widget.run_disp_button.setEnabled(False)
        self.sections["Displacement"].visibility_button.setEnabled(False)
        self.xPhys_valid = False
        QMessageBox.critical(self, "Runtime Error", error_msg)

    ################
    # DISPLACEMENT #
    ################

    def _run_displacement(self) -> None:
        """
        Start displacement computation/animation for the last optimization.

        If only a single displacement frame is requested it computes it
        synchronously; otherwise it launches a `DisplacementWorker` to
        compute frames in the background while updating the UI.
        """
        if self.worker is not None:
            QMessageBox.warning(
                self,
                "Displacement Warning",
                "A worker is already running.",
            )
            return
        if not self.xPhys_valid or self.u is None:
            QMessageBox.warning(
                self,
                "Displacement Warning",
                "You must run a successful optimization with a valid result before analyzing movement.",
            )
            return

        self.is_displaying_deformation = True
        self.last_displayed_frame_data = None
        self._saved_frames = []
        self.displacement_widget.button_stack.setCurrentWidget(
            self.displacement_widget.stop_disp_button
        )
        self.footer.create_button.setEnabled(False)

        QApplication.processEvents()

        self.last_params = self._gather_parameters()
        if self.last_params["Displacement"]["disp_iterations"] == 1:
            # Run single-frame logic directly
            self.status_bar.showMessage("Calculating single displacement frame...")
            QApplication.processEvents()  # Update UI
            from topoptcomec.core.displacements import single_linear_displacement

            nelx, nely, nelz = self.last_params["Dimensions"]["nelxyz"]
            self.last_displayed_frame_data = single_linear_displacement(
                self.u,
                nelx,
                nely,
                nelz,
                self.last_params["Displacement"]["disp_factor"],
            )
            self.replot()
            self._handle_displacement_finished("Single frame shown.")
            self.status_bar.showMessage("Single displacement plot shown.", 3000)
        else:
            self.footer.create_button.setEnabled(False)
            self.displacement_widget.run_disp_button.setEnabled(False)
            self.analysis_widget.run_analysis_button.setEnabled(False)
            self.status_bar.showMessage("Starting displacement computation...")

            self.progress_bar.setRange(
                0, self.last_params["Displacement"]["disp_iterations"] + 1
            )
            self.progress_bar.setValue(0)
            self.progress_bar.setVisible(True)

            self.worker = DisplacementWorker(self.last_params, self.xPhys, self.u)
            self.worker.progress.connect(self._update_displacement_progress)
            self.worker.frameReady.connect(self._update_animation_frame)
            self.worker.simulationFinished.connect(self._handle_displacement_finished)
            self.worker.error.connect(self._handle_displacement_error)
            self.worker.start()

    def _stop_displacement(self) -> None:
        """Requests the running displacement worker to stop."""
        if self.worker:
            self.displacement_widget.stop_disp_button.setText("Stopping...")
            self.displacement_widget.stop_disp_button.setEnabled(False)
            self.worker.request_stop()

    def _reset_displacement_view(self) -> None:
        """Resets the plot to the original, undeformed optimizer result."""
        self.is_displaying_deformation = False
        self.last_displayed_frame_data = None
        self.replot()  # Redraw the original view
        self.displacement_widget.run_disp_button.setEnabled(True)
        self.displacement_widget.button_stack.setCurrentWidget(
            self.displacement_widget.run_disp_button
        )

    def _update_displacement_progress(self, iteration: int) -> None:
        """Updates the progress bar and status message during displacement computation."""
        self.progress_bar.setValue(iteration)
        self.status_bar.showMessage(
            f"Running non-linear displacement: step {iteration}..."
        )

    def _update_animation_frame(self, frame_data: np.ndarray) -> None:
        """
        Update the main plot with a displacement animation frame.

        Parameters
        ----------
        frame_data : np.ndarray
            Frame data containing either a single-material flattened density
            field or multi-material (n_mat, nel) array depending on the
            current result.
        """
        # Safety check to ensure parameters are available
        if not self.last_params:
            return
        _nelx, _nely, nelz = self.last_params["Dimensions"]["nelxyz"]
        is_3d = nelz > 0
        self.last_displayed_frame_data = np.array(frame_data, copy=True)

        # _plot_material updates the existing 2D grid in place when possible
        self._plot_material(is_3d=is_3d, xPhys_data=frame_data)
        # Redraw overlays: this drops stale layers like previous forces,
        # regions, and especially the undeformed displacement preview that
        # were drawn prior to the animation starting.
        self._redraw_non_material_layers(is_3d=is_3d)

        # Render the scene to show the changes
        self._render()

        if self.last_params.get("Displacement", {}).get("save_frames", False):
            self._save_frame("displacement")

    def _on_displacement_preview_changed(self) -> None:
        """Refresh only the displacement-preview layer when the factor changes.

        Falls back to a full :meth:`replot` only when the preview section is
        hidden (in which case nothing visible needs updating but the camera
        message actor is irrelevant) or when a deformation view is active
        (handled inside :meth:`replot_partial`).
        """
        if self.sections["Displacement"].visibility_button.isChecked():
            self.replot_partial("displacement_preview")

    def _handle_displacement_finished(self, message: str) -> None:
        """Handles the results after displacement computation finishes successfully."""
        self.status_bar.showMessage(message, 5000)
        self.progress_bar.setVisible(False)
        self.footer.create_button.setEnabled(True)
        self.analysis_widget.run_analysis_button.setEnabled(True)
        self.displacement_widget.run_disp_button.setEnabled(False)
        self.displacement_widget.button_stack.setCurrentWidget(
            self.displacement_widget.reset_disp_button
        )
        self.displacement_widget.stop_disp_button.setText(
            " Stop"
        )  # Reset text for next run
        self.displacement_widget.stop_disp_button.setEnabled(True)
        self.is_displaying_deformation = True
        self._finalize_worker()
        self._save_animation(back_and_forth=True)

    def _handle_displacement_error(self, error_msg: str) -> None:
        """Handles any errors that occur during displacement computation."""
        self._finalize_worker()
        self.status_bar.showMessage("Displacements failed.", 5000)
        self.progress_bar.setVisible(False)
        self.footer.create_button.setEnabled(True)
        self.analysis_widget.run_analysis_button.setEnabled(True)
        self.displacement_widget.run_disp_button.setEnabled(True)
        QMessageBox.critical(self, "Displacement Runtime Error", error_msg)

    ############
    # Analysis #
    ############
    def _run_analysis(self) -> None:
        """Starts the analysis evaluation based on the last optimization result"""
        if self.worker is not None:
            QMessageBox.warning(
                self,
                "Analysis Warning",
                "A worker is already running.",
            )
            return
        if not self.xPhys_valid or self.u is None:
            QMessageBox.warning(
                self,
                "Analysis Warning",
                "You must run a successful optimization with a valid result before analyzing results.",
            )
            return

        aw = self.analysis_widget
        aw.run_analysis_button.setEnabled(False)
        aw.stop_analysis_button.setText(" Stop")
        aw.button_stack.setCurrentWidget(aw.stop_analysis_button)
        aw.stop_analysis_button.setEnabled(True)
        self.footer.create_button.setEnabled(False)
        self.progress_bar.setRange(0, 3)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.displacement_widget.run_disp_button.setEnabled(False)

        self.worker = AnalysisWorker(self.last_params, self.xPhys)
        self.worker.progress.connect(self._update_analysis_progress)
        self.worker.analysisFinished.connect(self._handle_analysis_finished)
        self.worker.error.connect(self._handle_analysis_error)
        self.worker.start()

    def _stop_analysis(self) -> None:
        """Requests the running analysis worker to stop."""
        if self.worker:
            self.analysis_widget.stop_analysis_button.setText(" Stopping...")
            self.analysis_widget.stop_analysis_button.setEnabled(False)
            self.worker.request_stop()

    def _update_analysis_progress(self, iteration: int) -> None:
        """Updates the progress bar and status message during analysis."""
        self.progress_bar.setValue(iteration)
        self.status_bar.showMessage(f"Running analysis: step {iteration}...")

    def _set_result_badge(self, label: QLabel, value: bool, ok: bool) -> None:
        """Set an analysis result label's text and semantic state badge."""
        label.setText("yes" if value else "no")
        label.setProperty("resultState", "ok" if ok else "bad")
        label.style().unpolish(label)
        label.style().polish(label)

    def _handle_analysis_finished(self, results: tuple[bool, bool, bool]) -> None:
        """Handles the results after analysis finishes successfully."""
        aw = self.analysis_widget
        # Checkerboard patterns are a defect: detecting them is a bad outcome.
        self._set_result_badge(aw.checkerboard_result, results[0], not results[0])
        self._set_result_badge(aw.watertight_result, results[1], results[1])
        self._set_result_badge(aw.threshold_result, results[2], results[2])
        if self.u is not None:
            performance = measure_performance(
                self.u, self.last_params["Dimensions"], self.last_params["Forces"]
            )
            for label, value in (
                (aw.input_displacement_result, performance.input_displacement),
                (aw.output_displacement_result, performance.output_displacement),
                (aw.displacement_ratio_result, performance.displacement_ratio),
            ):
                label.setText("-" if value is None else f"{value:.3g}")
            stress = self._stress()
            if np.any(np.isfinite(stress)):
                aw.max_stress_result.setText(f"{np.nanmax(stress):.3g}")
                aw.stress_map_cb.setEnabled(True)
        self.status_bar.showMessage("Analysis finished successfully.", 5000)
        self.progress_bar.setVisible(False)
        self.footer.create_button.setEnabled(True)
        aw.stop_analysis_button.setEnabled(False)
        aw.stop_analysis_button.setText(" Stop")  # Reset text for next run
        aw.button_stack.setCurrentWidget(aw.run_analysis_button)
        aw.run_analysis_button.setEnabled(True)
        self.displacement_widget.run_disp_button.setEnabled(True)
        self.footer.create_button.setEnabled(True)
        self._finalize_worker()

    def _on_stress_map_toggled(self, checked: bool) -> None:
        """Switch between the material and the stress colors."""
        if isinstance(self.worker, DisplacementWorker):
            return  # Frames are being drawn: applied when the view is reset
        if checked and self.is_displaying_deformation:
            # The map belongs to the undeformed shape.
            self._reset_displacement_view()
        else:
            self.replot_partial(LAYER_MATERIAL)

    def _handle_analysis_error(self, error_msg: str) -> None:
        """Handles any errors that occur during analysis."""
        self._finalize_worker()
        self.status_bar.showMessage("Analysis failed.", 5000)
        self.progress_bar.setVisible(False)
        self.footer.create_button.setEnabled(True)
        self.analysis_widget.run_analysis_button.setEnabled(True)
        QMessageBox.critical(self, "Analysis Runtime Error", error_msg)

    ########
    # Save #
    ########

    def _save_result_as(self, file_type: str) -> None:
        """
        Save the current result to disk in the requested format.

        Parameters
        ----------
        file_type : str
            One of `"png"`, `"vti"`, `"stl"`, or `"3mf"`. The function
            will present a file dialog and call the appropriate exporter.
        """
        if self.xPhys is None:
            return

        os.makedirs("results", exist_ok=True)

        # Base filename depending on preset
        if self.preset.presets_combo.currentText() != "Select a preset...":
            base_name = self.preset.presets_combo.currentText()
        else:
            base_name = (
                "result_3d"
                if self.last_params["Dimensions"]["nelxyz"][2] > 0
                else "result_2d"
            )

        # File dialog config
        filters = {
            "png": ("Save as PNG", "Portable Network Graphics (*.png)"),
            "vti": ("Save as VTI", "VTK Image Data (*.vti)"),
            "stl": ("Save as STL", "STL File (*.stl)"),
            "3mf": ("Save as 3MF", "3D Manufacturing File (*.3mf)"),
        }

        window_title, extension_filter = filters[file_type]
        default_path = f"results/{base_name}.{file_type}"

        filepath, _ = QFileDialog.getSaveFileName(
            self, window_title, default_path, extension_filter
        )
        if not filepath:  # user canceled
            return

        try:
            colors = self.last_params.get("Materials", {}).get("color", [])

            if file_type == "png":
                self._save_screenshot(filepath)

            elif file_type == "vti":
                success, error_msg = exporters.save_as_vti(
                    self.xPhys,
                    self.last_params["Dimensions"]["nelxyz"],
                    filepath,
                )
                if not success:
                    raise RuntimeError(error_msg)

            elif file_type == "stl":
                success, error_msg = exporters.save_as_stl(
                    self.xPhys,
                    self.last_params["Dimensions"]["nelxyz"],
                    filepath,
                )
                if not success:
                    raise RuntimeError(error_msg)

            elif file_type == "3mf":
                success, error_msg = exporters.save_as_3mf(
                    self.xPhys,
                    self.last_params["Dimensions"]["nelxyz"],
                    filepath,
                    colors,
                )
                if not success:
                    raise RuntimeError(error_msg)

            self.status_bar.showMessage(f"Result saved to {filepath}", 5000)

        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Save Error", f"Could not save the file:\n{e}")

    def _save_as_png(self) -> None:
        """Function connected to the save as PNG button."""
        self._save_result_as("png")

    def _save_as_vti(self) -> None:
        """Function connected to the save as VTI button."""
        self._save_result_as("vti")

    def _save_as_stl(self) -> None:
        """Function connected to the save as STL button."""
        self._save_result_as("stl")

    def _save_as_3mf(self) -> None:
        """Function connected to the save as 3MF button."""
        self._save_result_as("3mf")

    ###########
    # Presets #
    ###########

    def _load_presets(self) -> None:
        """Load the merged presets and populate the combo box.

        Built-in presets (and ``./presets.json``) are layered with the presets
        saved by the user, so new built-in presets of a release always show up.
        """
        try:
            layers = load_preset_layers()
            self.presets = layers.merged
            self._builtin_presets = layers.builtin
        except (OSError, ValueError, TypeError) as error:
            self.presets = {}
            self._builtin_presets = {}
            print(f"Presets could not be read ({error}). Starting fresh.")

        # Drop entries that are malformed or whose name is not a safe path
        # component. Presets are shareable files: a bad entry must not crash
        # the GUI or escape results/.
        invalid: dict[str, str] = {}
        for name, params in list(self.presets.items()):
            error = validate_preset_name(name) or validate_preset_structure(params)
            if error:
                invalid[name] = error
                del self.presets[name]
                self._builtin_presets.pop(name, None)
        if invalid:
            summary = "; ".join(f"{name}: {error}" for name, error in invalid.items())
            print(f"Ignoring invalid presets: {summary}")
            self.status_bar.showMessage(
                f"Ignored {len(invalid)} invalid preset(s).", 5000
            )

        self.preset.presets_combo.blockSignals(True)
        self.preset.presets_combo.clear()
        self.preset.presets_combo.addItem("Select a preset...")  # Index 0
        self.preset.presets_combo.addItems(sorted(self.presets.keys()))
        self.preset.presets_combo.blockSignals(False)
        self.preset.delete_preset_button.setEnabled(False)

    def _save_presets(self) -> None:
        """Save the presets owned by the user to the per-user file."""
        save_user_presets(self.presets, self._builtin_presets)
        self.status_bar.showMessage("Presets saved.", 3000)

    def _save_new_preset(self) -> None:
        """Prompts the user for a name and saves the current parameters."""
        preset_name, ok = QInputDialog.getText(
            self, "Save Preset", "Enter a name for this preset:"
        )

        if ok and preset_name:
            name_error = validate_preset_name(preset_name)
            if name_error:
                QMessageBox.warning(self, "Save Preset", name_error)
                return
            if preset_name in self.presets:
                reply = QMessageBox.question(
                    self,
                    "Overwrite Preset",
                    f"A preset named '{preset_name}' already exists. Overwrite it?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply == QMessageBox.StandardButton.No:
                    return  # User cancelled

            self.presets[preset_name] = self._gather_parameters()
            self._save_presets()
            self._load_presets()
            self.preset.presets_combo.setCurrentText(preset_name)
            self.preset.delete_preset_button.setEnabled(True)

    def _delete_selected_preset(self) -> None:
        """Deletes the currently selected preset after confirmation."""
        preset_name = self.preset.presets_combo.currentText()
        if preset_name not in self.presets:
            return

        if (
            preset_name in self._builtin_presets
            and self.presets[preset_name] == self._builtin_presets[preset_name]
        ):
            QMessageBox.information(
                self,
                "Delete Preset",
                f"'{preset_name}' is a built-in preset and cannot be deleted.",
            )
            return

        reply = QMessageBox.warning(
            self,
            "Delete Preset",
            f"You are about to permanently delete the preset '{preset_name}'.\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.Yes:
            del self.presets[preset_name]
            self._save_presets()
            self._load_presets()  # Reloads the list and disables the delete button
            if preset_name in self.presets:
                # Only a user copy of a built-in preset can be removed; the
                # built-in version is shown again.
                self.status_bar.showMessage(
                    f"Preset '{preset_name}' restored to its built-in version.",
                    3000,
                )
            else:
                self.status_bar.showMessage(f"Preset '{preset_name}' deleted.", 3000)

    def _is_worker_running(self) -> bool:
        """Whether the current worker is a live QThread.

        The isinstance check keeps tests and partially torn-down states (where
        ``self.worker`` is a stand-in object) from being mistaken for a run.
        """
        worker = self.worker
        return isinstance(worker, QThread) and worker.isRunning()

    def _on_preset_selected(self) -> None:
        """
        Apply the selected preset to the UI widgets and, if a cached result
        exists under `results/<preset>/`, load it into the viewer.
        """
        # Never block the GUI thread waiting for a running worker. Applying a
        # preset used to call _handle_optimization_results -> _finalize_worker
        # -> wait(), freezing the UI for the rest of the optimization.
        if self._is_worker_running():
            combo = self.preset.presets_combo
            combo.blockSignals(True)
            combo.setCurrentText(self._applied_preset_name)
            combo.blockSignals(False)
            self.status_bar.showMessage(
                "A computation is running. Stop it before switching presets.",
                5000,
            )
            return

        self.last_successful_xPhys = None
        self.update_mat_init_type_state()
        preset_name = self.preset.presets_combo.currentText()
        if preset_name in self.presets:
            try:
                # Also loads the preset's cached result, through
                # on_parameter_changed -> _sync_preset_selection.
                self._apply_parameters(self.presets[preset_name])
            except Exception as e:  # noqa: BLE001
                # A malformed preset must not leave the UI half-applied.
                self.status_bar.showMessage(
                    f"Preset '{preset_name}' is invalid: {e}", 5000
                )
                return
            self._applied_preset_name = preset_name
            self.preset.delete_preset_button.setEnabled(True)
            if self.u is not None:
                self.status_bar.showMessage(
                    f"Loaded cached result for {preset_name}.", 5000
                )

        else:
            self._applied_preset_name = "Select a preset..."
            self.preset.delete_preset_button.setEnabled(False)

    def _apply_parameters(self, params: dict) -> None:
        """Sets all UI widgets to the values from a given parameter dictionary."""
        self._block_all_parameter_signals(True)

        self._apply_dimensions_param(params)
        self._apply_materials_param(params)
        self._apply_regions_param(params)
        self._apply_forces_param(params)
        self._apply_supports_param(params)
        self._apply_optimizer_param(params)
        self._apply_displacement_param(params)

        # Unblock signals
        self._block_all_parameter_signals(False)

        # Manually trigger a single update. A preset replaces the whole
        # parameter set, so the previous density field is always stale.
        self._update_position_ranges()
        self.on_parameter_changed(force_reinit=True)
        self.status_bar.showMessage(
            f"Loaded preset: {self.preset.presets_combo.currentText()}", 3000
        )

    def _apply_dimensions_param(self, params: dict) -> None:
        """Applies dimension parameters from a preset dictionary."""
        Dimensions = params.get("Dimensions", {})
        self.dim_widget.nx.setValue(Dimensions.get("nelxyz", [1, 1, 1])[0])
        self.dim_widget.ny.setValue(Dimensions.get("nelxyz", [1, 1, 1])[1])
        self.dim_widget.nz.setValue(Dimensions.get("nelxyz", [1, 1, 1])[2])
        self.dim_widget.volfrac.setValue(Dimensions.get("volfrac", 0.3))
        self._update_position_ranges()

    def _apply_regions_param(self, params: dict) -> None:
        """Applies region parameters from a preset dictionary."""
        # Materials were applied just before this (signals blocked), so the
        # region combos still show the old palette; refresh them now.
        self._update_region_materials()
        pr = params.get("Regions", {})
        num_regions_in_preset = len(pr.get("rshape", []))
        current_num_regions = len(self.regions_widget.inputs)

        while current_num_regions > num_regions_in_preset:
            self.regions_widget.remove_region(current_num_regions - 1, False)
            current_num_regions -= 1
        while current_num_regions < num_regions_in_preset:
            self.regions_widget.add_region(emit_signal=False)
            current_num_regions += 1

        for i in range(num_regions_in_preset):
            rw = self.regions_widget.inputs[i]
            rw["rshape"].blockSignals(True)
            rw["rstate"].blockSignals(True)
            rw["rshape"].setCurrentText(pr["rshape"][i])
            rstate = pr["rstate"][i] if i < len(pr.get("rstate", [])) else "Void"
            if rstate != "Void":
                # Drop a material entry that no longer exists in the preset.
                try:
                    index = int(str(rstate).removeprefix("Material ")) - 1
                except ValueError:
                    index = -1
                if index < 0 or index >= len(self.materials_widget.inputs):
                    rstate = "Void"
            idx = rw["rstate"].findData(rstate)
            if idx == -1:
                idx = rw["rstate"].findData("Void")
            rw["rstate"].setCurrentIndex(idx if idx != -1 else 0)
            rw["rradius"].setValue(pr["rradius"][i])
            rw["rx"].setValue(pr["rx"][i])
            rw["ry"].setValue(pr["ry"][i])
            rz = pr.get("rz", [0] * num_regions_in_preset)
            rw["rz"].setValue(rz[i] if i < len(rz) else 0)
        self._connect_region_signals()

    def _apply_forces_param(self, params: dict) -> None:
        """Applies force parameters from a preset dictionary."""
        pf = params.get("Forces", {})

        # Input forces
        nb_input_forces = len(pf.get("fix", [])) if "fix" in pf else 0
        current_input_num = len(self.forces_widget.input_forces)
        while current_input_num > nb_input_forces:
            self.forces_widget.remove_force(current_input_num - 1, True, False)
            current_input_num -= 1
        while current_input_num < nb_input_forces:
            self.forces_widget.add_input_force(emit_signal=False)
            current_input_num += 1

        fiz = pf.get("fiz", [0] * nb_input_forces)
        for i in range(nb_input_forces):
            fw = self.forces_widget.input_forces[i]
            fw["fix"].setValue(pf["fix"][i])
            fw["fiy"].setValue(pf["fiy"][i])
            fw["fiz"].setValue(fiz[i] if i < len(fiz) else 0)
            fw["fidir"].setCurrentText(pf["fidir"][i])
            fw["finorm"].setValue(pf["finorm"][i])

        # Output forces
        nb_output_forces = len(pf.get("fox", [])) if "fox" in pf else 0
        current_output_num = len(self.forces_widget.output_forces)
        while current_output_num > nb_output_forces:
            self.forces_widget.remove_force(current_output_num - 1, False, False)
            current_output_num -= 1
        while current_output_num < nb_output_forces:
            self.forces_widget.add_output_force(emit_signal=False)
            current_output_num += 1

        foz = pf.get("foz", [0] * nb_output_forces)
        for i in range(nb_output_forces):
            fw = self.forces_widget.output_forces[i]
            fw["fox"].setValue(pf["fox"][i])
            fw["foy"].setValue(pf["foy"][i])
            fw["foz"].setValue(foz[i] if i < len(foz) else 0)
            fw["fodir"].setCurrentText(pf["fodir"][i])
            fw["fonorm"].setValue(pf["fonorm"][i])

        self._connect_forces_signals()

    def _apply_supports_param(self, params: dict) -> None:
        """Applies support parameters from a preset dictionary."""
        ps = params.get("Supports", {})
        num_supports_in_preset = len(ps.get("sx", []))
        current_num = len(self.supports_widget.inputs)
        while current_num > num_supports_in_preset:
            self.supports_widget.remove_support(current_num - 1, False)
            current_num -= 1
        while current_num < num_supports_in_preset:
            self.supports_widget.add_support(None, "XYZ", 0, False)
            current_num += 1
        sz = ps.get("sz", [0] * num_supports_in_preset)
        sr = ps.get("sr", [0] * num_supports_in_preset)
        for i in range(num_supports_in_preset):
            sw = self.supports_widget.inputs[i]
            sw["sx"].setValue(ps["sx"][i])
            sw["sy"].setValue(ps["sy"][i])
            sw["sz"].setValue(sz[i] if i < len(sz) else 0)
            sw["sdim"].setCurrentText(ps["sdim"][i])
            sw["sr"].setValue(sr[i] if i < len(sr) else 0)
        self._connect_support_signals()

    def _apply_materials_param(self, params: dict) -> None:
        """Applies material parameters from a preset dictionary."""
        pm = params.get("Materials", {})
        num_material_in_preset = len(pm.get("E", []))
        current_num = len(self.materials_widget.inputs)
        while current_num > num_material_in_preset:
            self.materials_widget.remove_material(current_num - 1, False)
            current_num -= 1
        while current_num < num_material_in_preset:
            self.materials_widget.add_material(emit_signal=False)
            current_num += 1
        for i in range(num_material_in_preset):
            mw = self.materials_widget.inputs[i]
            mw["E"].setValue(pm["E"][i])
            mw["nu"].setValue(pm["nu"][i])
            # percent and color can be optional, skip if missing
            percents = pm.get(
                "percent", [int(100 / num_material_in_preset)] * num_material_in_preset
            )
            mw["percent"].setValue(percents[i])
            color = pm.get("color", ["#000000"] * num_material_in_preset)
            mw["color"].set_color(color[i])
        self.materials_widget.mat_init_type.setCurrentIndex(pm.get("init_type", 0))
        self._connect_material_signals()

    def _apply_optimizer_param(self, params: dict) -> None:
        """Applies optimizer parameters from a preset dictionary."""
        po = params.get("Optimizer", {})
        self.optimizer_widget.opt_ft.setCurrentIndex(
            0
            if po.get("filter_type", "Sensitivity") == "Sensitivity"
            else 1
            if po.get("filter_type", "Sensitivity") == "Density"
            else 2
        )
        self.optimizer_widget.opt_fr.setValue(po.get("filter_radius_min", 1.3))
        self.optimizer_widget.opt_p.setValue(po.get("penal", 3.0))
        self.optimizer_widget.opt_eta.setValue(po.get("eta", 0.3))
        self.optimizer_widget.opt_max_change.setValue(po.get("max_change", 0.05))
        self.optimizer_widget.opt_n_it.setValue(po.get("n_it", 30))
        self.optimizer_widget.opt_solver.setCurrentText(po.get("solver", "Auto"))
        self.optimizer_widget.opt_analysis.setCurrentText(po.get("analysis", "Linear"))
        self.optimizer_widget.opt_load_factor.setValue(po.get("load_factor", 1.0))
        self.optimizer_widget.update_load_factor_state()
        self.optimizer_widget.save_frames_cb.setChecked(po.get("save_frames", False))

    def _apply_displacement_param(self, params: dict) -> None:
        """Applies displacement parameters from a preset dictionary."""
        Displacement = params.get("Displacement", {})
        self.displacement_widget.mov_disp.setValue(Displacement.get("disp_factor", 1.0))
        self.displacement_widget.mov_iter.setValue(
            Displacement.get("disp_iterations", 1)
        )
        self.displacement_widget.save_frames_cb.setChecked(
            Displacement.get("save_frames", False)
        )

    def _connect_forces_signals(self) -> None:
        """Connect on_parameter_changed signals to all current forces widgets.

        Each widget is connected at most once; the ``_signals_connected``
        flag on the widget dict prevents duplicate connections when this
        method is called again (e.g. when applying a preset or adding a
        row). New rows get connected; existing rows are skipped; removed
        rows are garbage-collected along with their connections.
        """
        for force_group in self.forces_widget.input_forces:
            if force_group.get("_signals_connected"):
                continue
            force_group["fix"].valueChanged.connect(self.on_parameter_changed)
            force_group["fiy"].valueChanged.connect(self.on_parameter_changed)
            force_group["fiz"].valueChanged.connect(self.on_parameter_changed)
            force_group["fidir"].currentIndexChanged.connect(self.on_parameter_changed)
            force_group["finorm"].valueChanged.connect(self.on_parameter_changed)
            force_group["_signals_connected"] = True
        for force_group in self.forces_widget.output_forces:
            if force_group.get("_signals_connected"):
                continue
            force_group["fox"].valueChanged.connect(self.on_parameter_changed)
            force_group["foy"].valueChanged.connect(self.on_parameter_changed)
            force_group["foz"].valueChanged.connect(self.on_parameter_changed)
            force_group["fodir"].currentIndexChanged.connect(self.on_parameter_changed)
            force_group["fonorm"].valueChanged.connect(self.on_parameter_changed)
            force_group["_signals_connected"] = True

    def _connect_support_signals(self) -> None:
        """Connect on_parameter_changed signals to all current support widgets."""
        for support_group in self.supports_widget.inputs:
            if support_group.get("_signals_connected"):
                continue
            support_group["sx"].valueChanged.connect(self.on_parameter_changed)
            support_group["sy"].valueChanged.connect(self.on_parameter_changed)
            support_group["sz"].valueChanged.connect(self.on_parameter_changed)
            support_group["sdim"].currentIndexChanged.connect(self.on_parameter_changed)
            support_group["sr"].valueChanged.connect(self.on_parameter_changed)
            support_group["_signals_connected"] = True
            # there is a special "nbSupportsChanged" signal for the remove button

    def _connect_region_signals(self) -> None:
        """Connect on_parameter_changed signals to all current region widgets."""
        for region_group in self.regions_widget.inputs:
            if region_group.get("_signals_connected"):
                continue
            region_group["rshape"].currentIndexChanged.connect(
                self.on_parameter_changed
            )
            region_group["rstate"].currentIndexChanged.connect(
                self.on_parameter_changed
            )
            region_group["rradius"].valueChanged.connect(self.on_parameter_changed)
            region_group["rx"].valueChanged.connect(self.on_parameter_changed)
            region_group["ry"].valueChanged.connect(self.on_parameter_changed)
            region_group["rz"].valueChanged.connect(self.on_parameter_changed)
            region_group["_signals_connected"] = True
            # there is a special "nbRegionsChanged" signal for the remove button

    ############
    # BINARIZE #
    ############

    def _on_binarize_clicked(self) -> None:
        """Applies a 0-or-1 threshold to the displayed result."""
        if self.xPhys is None:
            return

        # Define a threshold. Values below this are considered "white".
        threshold = 0.5

        self.xPhys = np.where(self.xPhys > threshold, 1.0, 0.0)
        self.analysis_widget.reset_results()  # they describe the previous design
        self.last_successful_xPhys = (
            self.xPhys.copy() if self.xPhys is not None else None
        )
        self.update_mat_init_type_state()

        self.replot()
        self.status_bar.showMessage("View binarized.", 3000)

        self.footer.binarize_button.setEnabled(False)

        # Validate density after binarization (> 1%)
        if not result_cache.has_structure(self.xPhys):
            self.xPhys_valid = False
            self.footer.save_button.setEnabled(False)
            self.analysis_widget.run_analysis_button.setEnabled(False)
            self.displacement_widget.run_disp_button.setEnabled(False)
            self.sections["Displacement"].visibility_button.setEnabled(False)
        else:
            self.xPhys_valid = True

    #########
    # THEME #
    #########

    def _set_theme(self, theme_name: str, initial_setup: bool = False) -> None:
        """
        Applies a theme stylesheet to the application GUI only.

        Parameters
        ----------
        theme_name : str
            Name of the theme to apply ("light" or "dark").
        initial_setup : bool
            Whether this is the initial setup of the application.
        """
        stylesheet = (
            LIGHT_THEME_STYLESHEET if theme_name == "light" else DARK_THEME_STYLESHEET
        )
        QApplication.instance().setStyleSheet(stylesheet)
        self.current_theme = theme_name
        icons._set_theme(theme_name)

        # On the very first run, we need to style the plot once.
        # Afterwards, the plot theme is never touched again.
        if initial_setup:
            self._style_plot_default()

    def _toggle_theme(self) -> None:
        """Switches between light and dark themes."""
        if self.current_theme == "light":
            self._set_theme("dark")
        else:
            self._set_theme("light")
        self._update_ui_icons()

    def _update_ui_icons(self) -> None:
        """
        Resets all icons in the UI to force them to be re-fetched from the
        now theme-aware IconProvider.
        """
        # Update the theme button itself
        if self.current_theme == "dark":
            self.header.theme_button.setIcon(icons._get("sun"))
            self.header.theme_button.setToolTip("Switch to light theme")
        else:
            self.header.theme_button.setIcon(icons._get("moon"))
            self.header.theme_button.setToolTip("Switch to dark theme")

        # Update header icons
        self.header.help_button.setIcon(icons._get("help"))
        self.header.issue_button.setIcon(icons._get("bug"))
        self.header.update_button.setIcon(icons._get("update"))
        # Update analysis icons
        self.analysis_widget.run_analysis_button.setIcon(icons._get("search"))
        self.analysis_widget.stop_analysis_button.setIcon(icons._get("stop"))
        # Update presets icons
        self.preset.save_preset_button.setIcon(icons._get("save"))
        self.preset.delete_preset_button.setIcon(icons._get("delete"))
        # Update dimensions icons
        self.dim_widget.scale_button.setIcon(icons._get("scale"))
        # Update displacement icons
        self.displacement_widget.run_disp_button.setIcon(icons._get("move"))
        self.displacement_widget.stop_disp_button.setIcon(icons._get("stop"))
        self.displacement_widget.reset_disp_button.setIcon(icons._get("reset"))
        # Update footer icons
        self.footer.create_button.setIcon(icons._get("create"))
        self.footer.stop_button.setIcon(icons._get("stop"))
        self.footer.save_button.setIcon(icons._get("save"))
        # Reapply the estimated-time color (the global stylesheet re-polish can
        # reset the button's background to the default primary color).
        color = getattr(self.footer, "_create_color", "#00FF0D")
        self.footer.set_create_button_color(color)

        # Update dynamic icons (like the visibility and collapsible arrows)
        for section in self.sections.values():
            section.update_all_icons()

    def _open_github_link(self) -> None:
        """Opens the specified URL in the user's default web browser."""
        url = QUrl("https://github.com/ninja7v/TopoptComec")
        QDesktopServices.openUrl(url)

    def _open_wiki_link(self) -> None:
        """Opens the specified URL in the user's default web browser."""
        url = QUrl("https://github.com/ninja7v/TopoptComec/wiki")
        QDesktopServices.openUrl(url)

    def _open_issue_link(self) -> None:
        """Opens the specified URL in the user's default web browser."""
        url = QUrl("https://github.com/ninja7v/TopoptComec/issues")
        QDesktopServices.openUrl(url)

    ##########
    # UPDATE #
    ##########

    def _check_for_updates(self) -> None:
        """Checks GitHub in the background and reports the result simply."""
        if (
            self.update_check_worker is not None
            or self.update_install_worker is not None
        ):
            return

        self.header.update_button.setEnabled(False)
        self.status_bar.showMessage("Checking for updates...")
        worker = UpdateCheckWorker(self)
        worker.checked.connect(self._on_update_checked)
        worker.failed.connect(self._on_update_check_failed)
        worker.finished.connect(self._on_update_check_finished)
        self.update_check_worker = worker
        worker.start()

    def _on_update_checked(self, outcome: tuple[UpdateCheck, UpdatePlan]) -> None:
        """Announce whether an update exists and ask before installing it."""
        check, plan = outcome
        self._last_update_check = check

        if not check.update_available:
            self.status_bar.showMessage("TopoptComec is up to date.", 5000)
            QMessageBox.information(
                self,
                "TopoptComec Updates",
                f"You already run the latest version (v{check.latest_version}).",
            )
            return

        if not plan.supported:
            self.status_bar.showMessage(
                f"Version v{check.latest_version} is available.", 5000
            )
            QMessageBox.information(
                self,
                "TopoptComec Updates",
                f"Version v{check.latest_version} is available, but it must be "
                f"installed manually.\n\n{plan.instructions}",
            )
            return

        reply = QMessageBox.question(
            self,
            "TopoptComec Updates",
            f"Would you like to update from your (v{check.installed_version}) "
            f"version to the latest version (v{check.latest_version})?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            self.status_bar.showMessage("Update cancelled.", 5000)
            return
        self._install_update(check, plan)

    def _install_update(self, check: UpdateCheck, plan: UpdatePlan) -> None:
        """Installs the confirmed update in a background thread."""
        if self.update_install_worker is not None:
            return

        self.header.update_button.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.status_bar.showMessage("Updating TopoptComec...")
        worker = UpdateInstallWorker(check, plan, self)
        worker.progressChanged.connect(self._on_update_progress)
        worker.installed.connect(self._on_update_installed)
        worker.failed.connect(self._on_update_install_failed)
        worker.finished.connect(self._on_update_install_finished)
        self.update_install_worker = worker
        worker.start()

    def _on_update_progress(self, percent: int, message: str) -> None:
        """Shows update progress in the status bar and progress bar."""
        self.progress_bar.setValue(max(0, min(100, percent)))
        self.status_bar.showMessage(message)

    def _on_update_installed(self, result: UpdateResult) -> None:
        """Reports a successful update and the required restart."""
        self.progress_bar.setVisible(False)
        message = result.message
        if result.restart_required and "restart" not in message.lower():
            message += " Restart TopoptComec to use the new version."
        self.status_bar.showMessage(message, 10000)
        QMessageBox.information(self, "TopoptComec Updates", message)

    def _on_update_install_failed(self, message: str) -> None:
        """Reports a failed update with recovery instructions."""
        self.progress_bar.setVisible(False)
        self.status_bar.showMessage("Update failed.", 5000)
        page = (
            self._last_update_check.release.page_url
            if self._last_update_check is not None
            else "https://github.com/ninja7v/TopoptComec/releases"
        )
        QMessageBox.critical(
            self,
            "TopoptComec Updates",
            f"{message}\n\nYour existing installation was left unchanged. "
            f"You can retry, or install the new version manually from:\n{page}",
        )

    def _on_update_check_failed(self, message: str) -> None:
        """Reports a failed update check without blocking the application."""
        self.status_bar.showMessage("Could not check for updates.", 5000)
        QMessageBox.warning(
            self,
            "TopoptComec Updates",
            f"Could not check for updates: {message}",
        )

    def _on_update_check_finished(self) -> None:
        """Releases the check worker and re-enables the update button."""
        worker = self.sender()
        if isinstance(worker, QThread):
            worker.wait()
            worker.deleteLater()
        if self.update_check_worker is worker:
            self.update_check_worker = None
        if self.update_install_worker is None:
            self.header.update_button.setEnabled(True)

    def _on_update_install_finished(self) -> None:
        """Releases the install worker and re-enables the update button."""
        worker = self.sender()
        if isinstance(worker, QThread):
            worker.wait()
            worker.deleteLater()
        if self.update_install_worker is worker:
            self.update_install_worker = None
        self.header.update_button.setEnabled(True)

    def update_mat_init_type_state(self) -> None:
        """Enable or disable the 'From current result' option in the materials initialization combobox."""
        if not hasattr(self, "materials_widget") or self.materials_widget is None:
            return
        has_result = self.last_successful_xPhys is not None
        combo = self.materials_widget.mat_init_type
        model = combo.model()
        if model is not None and hasattr(model, "item"):
            item = model.item(3)
            if item is not None:
                item.setEnabled(has_result)
        if not has_result and combo.currentIndex() == 3:
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)

    def _infer_old_res(
        self, arr: np.ndarray, new_res: tuple[int, int, int]
    ) -> tuple[int, int, int]:
        """Infer the old resolution of a density array given the new resolution."""
        arr_size = arr.shape[1] if arr.ndim == 2 else arr.size
        nx_new, ny_new, nz_new = new_res
        is_3d = nz_new > 0
        nel_new = nx_new * ny_new * (nz_new if is_3d else 1)
        if arr_size == nel_new:
            return new_res

        if is_3d:
            factor = (arr_size / nel_new) ** (1 / 3)
            nx_old = max(1, round(nx_new * factor))
            ny_old = max(1, round(ny_new * factor))
            nz_old = max(1, round(nz_new * factor))
            return (nx_old, ny_old, nz_old)
        else:
            target_ny = np.sqrt(arr_size * ny_new / nx_new)
            # Search divisors of arr_size for the one closest to the aspect
            # ratio implied by new_res. Guarantees nx_old * ny_old == arr_size.
            best_ny = 1
            best_err = float("inf")
            for dy in range(1, math.isqrt(arr_size) + 1):
                if arr_size % dy == 0:
                    for cand in (dy, arr_size // dy):
                        err = abs(cand - target_ny)
                        if err < best_err:
                            best_err = err
                            best_ny = cand
            ny_old = best_ny
            nx_old = arr_size // ny_old
            return (nx_old, ny_old, 0)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Close the PyVista plotter when the app is closed"""
        if any(
            worker is not None and worker.isRunning()
            for worker in (self.update_check_worker, self.update_install_worker)
        ):
            QMessageBox.warning(
                self,
                "TopoptComec Updates",
                "An update operation is in progress. "
                "Please wait for it to finish before closing.",
            )
            event.ignore()
            return
        # Stop and join any running computation before Qt destroys the window.
        # Otherwise the QThread is garbage-collected while its run() is still
        # executing, which aborts the whole process with
        # "QThread: Destroyed while thread is still running".
        if self.worker is not None:
            self.worker.request_stop()
            if not self.worker.wait(5000):
                # A single FEM solve cannot be interrupted cooperatively.
                # Terminating the thread is the last resort to avoid aborting
                # the process during shutdown.
                self.worker.terminate()
                self.worker.wait(5000)
            self.worker = None
        # Needed for the tests
        if self.plotter is not None:
            self.plotter.close()
        super().closeEvent(event)
