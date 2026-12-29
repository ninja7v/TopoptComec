# topoptcomec/time_estimation.py
# MIT License - Copyright (c) 2025-2026 Luc Prevost
# Estimate the duration of an optimization, before and during the run.
#
# Before the run, a formula fitted on a reference computer gives a duration.
# Every completed run then stores how much slower or faster this computer was,
# in ``~/.topoptcomec/timings.json``, to correct the next estimates.

from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path
from typing import ClassVar

from topoptcomec.core.fem import uses_direct_solver


def timings_path() -> Path:
    """File holding the corrections learned on this computer."""
    return Path.home() / ".topoptcomec" / "timings.json"


def load_corrections() -> dict[str, float]:
    """Read the learned corrections (empty when missing or unreadable)."""
    try:
        return json.loads(timings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def format_duration(seconds: float) -> str:
    """Write a duration with the precision an estimate deserves."""
    if seconds < 10:
        return "a few seconds"
    if seconds < 57.5:
        return f"about {5 * round(seconds / 5)} s"
    minutes = seconds / 60
    if minutes < 59.5:
        return f"about {max(1, round(minutes))} min"
    return f"about {round(minutes / 60, 1):g} h"


class TimeEstimation:
    """
    Estimate the duration of an optimization from its parameters.

    Parameters
    ----------
    params : dict
        Complete parameters dictionary as produced by ``_gather_parameters``.
    """

    #: Upper bound in seconds and color of the GUI's "Create" button.
    _TIERS: ClassVar[list[tuple[float, str]]] = [
        (10, "#00FF0D"),
        (60, "#91FF00"),
        (600, "#FBC02D"),
        (3600, "#FF7300"),
        (math.inf, "#FF0000"),
    ]
    # Seconds per iteration, ``a * size**b``, fitted on the presets and on
    # scaled copies of them (Ryzen AI 9 HX 470, SuperLU). The direct solver is
    # predicted within about 30%. The iterative one depends on the design
    # itself and can be off by a factor of 3 or more; it solves the load cases
    # one after the other.
    _DIRECT_2D: ClassVar[tuple[float, float]] = (3.5e-7, 1.33)
    _DIRECT_3D: ClassVar[tuple[float, float]] = (8.0e-9, 2.01)
    _ITERATIVE: ClassVar[tuple[float, float]] = (3.2e-9, 2.08)
    #: A non-linear iteration solves many linear systems (Newton, load steps).
    _NONLINEAR_FACTOR: ClassVar[float] = 9.0

    def __init__(self, params: dict) -> None:
        self.params: dict = params
        nelx, nely, nelz = params.get("Dimensions", {}).get("nelxyz", [1, 1, 1])
        optimizer: dict = params.get("Optimizer", {})
        self._is_3d: bool = nelz > 0
        # Degrees of freedom; the few fixed by the supports are negligible.
        self._size: int = (nelx + 1) * (nely + 1) * (nelz + 1) * (2 + self._is_3d)
        self._nonlinear: bool = optimizer.get("analysis", "Linear") == "Nonlinear"
        self._n_it: int = int(optimizer.get("n_it", 50))
        self._direct: bool = uses_direct_solver(
            optimizer.get("solver", "Auto"), self._size, nelx, nely, self._is_3d
        )

    def _kind(self) -> str:
        """Kind of computation: each one has its own correction."""
        dimension = "3D" if self._is_3d else "2D"
        solver = "direct" if self._direct else "iterative"
        analysis = "nonlinear" if self._nonlinear else "linear"
        return f"{dimension} {solver} {analysis}"

    def _reference_seconds(self, iterations: int) -> float:
        """Duration of ``iterations`` iterations on the reference computer."""
        if self._direct:
            a, b = self._DIRECT_3D if self._is_3d else self._DIRECT_2D
        else:
            a, b = self._ITERATIVE
            forces: dict = self.params.get("Forces", {})
            cases = [
                key
                for key in ("fidir", "fodir")
                if any(direction != "-" for direction in forces.get(key, []))
            ]
            a *= max(1, len(cases))
        if self._nonlinear:
            a *= self._NONLINEAR_FACTOR
        # The final design is solved once more after the last iteration.
        return (iterations + 1) * a * self._size**b

    def seconds(self) -> float:
        """Estimated duration if every iteration is used."""
        correction = load_corrections().get(self._kind(), 1.0)
        return self._reference_seconds(self._n_it) * correction

    def indicators(self) -> tuple[str, str]:
        """
        Return ``(color, label)`` of the optimization.

        ``color`` is the hex color of the GUI's "Create" button; ``label`` is
        the duration shown in its tooltip and in the CLI.
        """
        seconds = self.seconds()
        color = next(color for limit, color in self._TIERS if seconds < limit)
        if not self._direct:
            detail = " (very approximate with the iterative solver)"
        elif self._kind() in load_corrections():
            detail = " on this computer"
        else:
            detail = " (rough estimate, refined after a first run)"
        return color, format_duration(seconds) + detail

    def learn(self, elapsed: float, iterations: int) -> None:
        """
        Correct the next estimates with the duration of a completed run.

        Parameters
        ----------
        elapsed : float
            Measured duration, in seconds.
        iterations : int
            Number of iterations done (fewer than ``n_it`` once converged).
        """
        if elapsed <= 0 or iterations < 1:
            return
        measured = elapsed / self._reference_seconds(iterations)
        corrections = load_corrections()
        previous = corrections.get(self._kind(), measured)
        # Averaging (geometrically) smooths out runs on a busy computer.
        corrections[self._kind()] = math.sqrt(previous * measured)
        try:
            timings_path().parent.mkdir(parents=True, exist_ok=True)
            timings_path().write_text(json.dumps(corrections, indent=2))
        except OSError:
            pass  # Only an estimate: never disturb a finished optimization.


class RunTimer:
    """
    Follow a run and predict the time left from its latest iterations.

    Iterations get slower or faster as the design takes shape, so the average
    since the start would be misleading.

    Parameters
    ----------
    n_it : int
        Maximum number of iterations of the run.
    """

    _WINDOW: ClassVar[int] = 5

    def __init__(self, n_it: int) -> None:
        self._n_it: int = n_it
        self._start: float = time.perf_counter()
        self._marks: deque[tuple[int, float]] = deque(maxlen=self._WINDOW + 1)
        self.iterations: int = 0

    @property
    def elapsed(self) -> float:
        """Seconds since the start of the run."""
        return time.perf_counter() - self._start

    def update(self, iteration: int) -> str | None:
        """
        Record the end of ``iteration``.

        Returns
        -------
        str | None
            Time left such as ``"about 3 min left"``, or None while unknown
            (first iterations) and once the last iteration is done.
        """
        if not self._marks or iteration > self.iterations:
            self._marks.append((iteration, self.elapsed))
            self.iterations = iteration
        if iteration < 2 or iteration >= self._n_it:
            return None
        (first, start), (last, end) = self._marks[0], self._marks[-1]
        per_iteration = (end - start) / (last - first)
        # One more solve follows the last iteration.
        return f"{format_duration((self._n_it - last + 1) * per_iteration)} left"
