# tests/test_time_estimation.py
# MIT License - Copyright (c) 2025-2026 Luc Prevost
# Tests for the duration estimates.

import pytest

from topoptcomec import time_estimation
from topoptcomec.time_estimation import (
    RunTimer,
    TimeEstimation,
    format_duration,
    timings_path,
)


def _params(nelxyz=(100, 50, 0), **optimizer) -> dict:
    return {
        "Dimensions": {"nelxyz": list(nelxyz), "volfrac": 0.3},
        "Forces": {"fidir": ["X:\u2192"], "fodir": ["X:\u2192"]},
        "Optimizer": {"n_it": 30, "solver": "Auto", **optimizer},
    }


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (3, "a few seconds"),
        (42, "about 40 s"),
        (58, "about 1 min"),
        (266, "about 4 min"),
        (3590, "about 1 h"),
        (5400, "about 1.5 h"),
        (86400, "about 24 h"),
    ],
)
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text


@pytest.mark.parametrize(
    ("nelxyz", "optimizer", "measured"),
    [
        ((400, 80, 0), {"n_it": 45}, 28),  # Bird_2D
        ((240, 60, 0), {"n_it": 60}, 18),  # Bridge_2D
        ((26, 26, 14), {"n_it": 50}, 754),  # KeyboardKey_3D
        ((180, 130, 0), {"n_it": 45, "analysis": "Nonlinear"}, 235),  # Butterfly_2D
    ],
)
def test_estimates_match_measured_runs(nelxyz, optimizer, measured):
    """Durations measured on the reference computer, within a factor of 2."""
    seconds = TimeEstimation(_params(nelxyz, **optimizer)).seconds()
    assert measured / 2 < seconds < measured * 2


def test_solver_choice_changes_the_estimate():
    """A forced iterative solver is far slower on a large 2D domain."""
    auto = TimeEstimation(_params((300, 180, 0)))
    iterative = TimeEstimation(_params((300, 180, 0), solver="Iterative"))
    assert iterative.seconds() > 5 * auto.seconds()
    assert "very approximate" in iterative.indicators()[1]


def test_estimates_learn_from_completed_runs():
    """A run corrects the estimates of its own kind."""
    linear = TimeEstimation(_params())
    nonlinear = TimeEstimation(_params(analysis="Nonlinear"))
    reference, reference_nonlinear = linear.seconds(), nonlinear.seconds()
    assert "rough" in linear.indicators()[1]

    linear.learn(3 * reference, 30)
    assert linear.seconds() == pytest.approx(3 * reference)
    assert nonlinear.seconds() == reference_nonlinear
    assert linear.indicators()[1].endswith("on this computer")
    assert "rough" in nonlinear.indicators()[1]

    # Converged after 10 of the 30 iterations, at the same speed.
    linear.learn(3 * reference * 11 / 31, 10)
    assert linear.seconds() == pytest.approx(3 * reference)


def test_unreadable_corrections_are_ignored():
    reference = TimeEstimation(_params()).seconds()
    timings_path().parent.mkdir(parents=True)
    timings_path().write_text("not json")
    assert TimeEstimation(_params()).seconds() == reference


def test_time_left_follows_the_latest_iterations(monkeypatch):
    """Iterations slowing down from 1 s to 60 s: the average would mislead."""
    now = [0.0]
    monkeypatch.setattr(time_estimation.time, "perf_counter", lambda: now[0])
    timer = RunTimer(20)
    assert timer.update(0) is None
    for iteration in range(1, 16):
        now[0] += 1 if iteration <= 10 else 60
        text = timer.update(iteration)
        if iteration == 1:
            assert text is None
        elif iteration == 10:
            assert text == "about 10 s left"
    assert text == "about 6 min left"  # 5 iterations and the final solve
    for iteration in range(16, 21):
        text = timer.update(iteration)
    assert text is None
    assert timer.update(20) is None  # the final design is emitted again
    assert timer.iterations == 20
