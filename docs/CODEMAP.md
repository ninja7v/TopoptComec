# Codebase Map

Quick map of the repository.

## Root

- `main.py`: convenience wrapper, delegates to `topoptcomec/__main__:main`
- `topoptcomec/__main__.py`: application entry point (console script target)
- `pyproject.toml`: package metadata, dependencies, console script
- `requirements.txt`: runtime dependencies
- `requirements-dev.txt`: dev/test dependencies
- `TopoptComec.spec`: PyInstaller spec for the standalone build
- `README.md`: user-facing overview
- `CONTRIBUTING.md`: contribution guide
- `LICENSE.txt`: license

## Source

### `topoptcomec/`
- `__main__.py`: application entry point (console script target)
- `exporters.py`: PNG, GIF, STL, VTI, 3MF export (shared by GUI and CLI)
- `parameter_check.py`: `ParameterCheck` class, parameter validation (shared)
- `preset_normalization.py`: canonical parameter dictionary used for hashing and comparison (shared by GUI and CLI)
- `time_estimation.py`: duration of an optimization, before and during the run (shared)
- `presets_io.py`: preset layers (built-in / per-user / local), merge and user save
- `result_cache.py`: parameter hash and validated density-field cache (shared by GUI and CLI)
- `presets.json`: packaged default preset definitions
- `version.py`: single authoritative application version

### `topoptcomec/core/`
- `grid.py`: `StructuredGrid`, canonical element/node ordering and reshapes
- `model.py`: typed problem definition (`Load`, `Support`, `Region`)
- `preset_format.py`: legacy preset dictionary -> typed model translation
- `fem.py`: FEM model and solves
- `nonlinear.py`: geometrically non-linear FEM (large displacements)
- `direct_solver.py`: sparse direct factorisation (SuperLU / optional PARDISO)
- `optimizers.py`: optimization loops (single- and multi-material)
- `initializers.py`: density initialization
- `displacements.py`: displacement simulation
- `analyzers.py`: result checks and port displacements
- `stress.py`: von Mises stress of a result
- `post_processing.py`: density/displacement field rescaling

### `topoptcomec/update/`
- `service.py`: update check and version comparison
- `github.py`: GitHub Releases client and release metadata validation
- `installer.py`: installation detection, git fast-forward updates
- `models.py`, `errors.py`, `transport.py`: shared data types, typed errors, stdlib HTTP transport

### `topoptcomec/cli/`
- `cli.py`: CLI execution, preset loading, parallel runs, export dispatch
- `cli_preview.py`: terminal rendering of density fields
- `update.py`: `topoptcomec update` command

### `topoptcomec/gui/`
- `main_window.py`: main window and action flow
- `parameter_manager.py`: parameter gathering, normalization, and scaling
- `widgets.py`: GUI widgets
- `plotting.py`: PyVista/PyVistaQt plotting and visualization
- `workers.py`: background workers (optimization, analysis, displacement, updates)
- `themes.py`: stylesheets
- `icons.py`: icon handling
- `resource_path_finder.py`: path getter

## Tests

- `tests/test_cli.py`: CLI behavior (mocked and end-to-end)
- `tests/test_fem.py`: FEM behavior
- `tests/test_numerics.py`: stiffness matrices vs Gauss quadrature, finite-difference sensitivity checks, solver equivalence, filter behavior
- `tests/test_nonlinear.py`: non-linear solver (tangent and sensitivity checks against finite differences, load control, non-linear optimization)
- `tests/test_optimizers.py`: optimizer behavior
- `tests/test_initializers.py`: initializer behavior
- `tests/test_displacements.py`: displacement behavior
- `tests/test_analyzers.py`: analyzer behavior
- `tests/test_time_estimation.py`: duration estimates and time left
- `tests/test_stress.py`: von Mises stress and its map
- `tests/test_exporters.py`: exporter behavior
- `tests/test_presets_io.py`: presets file resolution (local / per-user / packaged)
- `tests/test_parameter_validation.py`: GUI parameter validation
- `tests/test_main_window.py`: main window behavior
- `tests/test_graphic_interaction.py`: GUI interaction, preset apply, plotting, and signal-connection behavior
- `tests/test_widgets.py`: widget behavior
- `tests/test_workers.py`: worker behavior
- `tests/test_main.py`: entry-point dispatch (GUI vs CLI)
- `tests/test_update.py`: version checks, transport, git installation, CLI, and GUI update flow
- `tests/conftest.py`: shared fixtures
- `tests/presets_test.json`: preset fixture data
- `tests/references/`: result references (`regenerate_references.py` rebuilds them after intentional numerical changes)

## Documentation

- `docs/ARCHITECTURE.md`: high-level system design
- `docs/CODEMAP.md`: this file
- `docs/GLOSSARY.md`: terminology
- `docs/EXAMPLE.md`: usage examples
- `docs/UPDATING.md`: update mechanisms, safety, and release checklist
- `docs/SKILL.md`: agent-oriented repo guide

## Assets and Output

- `topoptcomec/icons/`: GUI SVG assets (packaged)
- `results/`: generated output files (default CLI output directory, tracked so regenerated results show up in diffs)
