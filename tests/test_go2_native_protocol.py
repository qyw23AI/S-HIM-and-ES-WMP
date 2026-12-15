"""Protect the old native suite and isolate its scoring from extended replays."""

from itertools import product

from graduation.evaluation.go2_native_protocol import STANDARD_CASES, suite_cases, summarize_cases
from scripts.eval_go2_native import parse_args


def test_native_case_suites_preserve_standard_and_cover_full_extended_grid():
    assert parse_args(["model.pt"]).suite == "standard"
    assert suite_cases("standard") == (
        (0.3, 0.0),
        (0.6, 0.0),
        (0.8, 0.0),
        (0.6, 0.065),
        (0.6, 0.085),
    )
    expected = set(product((0.3, 0.6, 0.8, 1.2, 1.5), (0.0,)))
    expected.update(product((0.6, 0.8, 1.0), (0.065, 0.085, 0.1, 0.12, 0.14, 0.16, 0.18, 0.20)))
    assert len(suite_cases("extended")) == 29
    assert set(suite_cases("extended")) == expected
    selected = suite_cases("extended", stair_speed=1.0)
    assert len(selected) == 13 and {v for v, h in selected if h} == {1.0}
    for height in (0.16, 0.18, 0.20):
        args = parse_args(["model.pt", "--speed", "0.8", "--step-height", str(height)])
        assert args.height == height


def test_extended_results_do_not_change_legacy_gates_or_standard_energy():
    standard = {
        case: dict(metrics={"vx": case[0]}, passes=1, first_tread=2, energy_nj_per_decision=10.0)
        for case in STANDARD_CASES
    }
    before = summarize_cases(standard)
    extended = dict(standard)
    for case in suite_cases("extended"):
        extended.setdefault(
            case, dict(metrics={"vx": case[0]}, passes=0, first_tread=0, energy_nj_per_decision=80.0)
        )

    after = summarize_cases(extended)
    assert after["standard_complete"] and after["extended_complete"]
    assert after["extended_cases_completed"] == after["extended_cases_total"] == 29
    assert after["stairs"] == before["stairs"] == [1, 1]
    assert after["first_tread"] == before["first_tread"] == [2, 2]
    assert after["gates"] == before["gates"]
    assert after["mean_energy_nj_per_decision"] == before["mean_energy_nj_per_decision"] == 10.0
    assert after["trials"]["1mps_20cm"]["passes"] == 0
    legacy_extended = summarize_cases({case: row for case, row in extended.items() if case[1] <= 0.14})
    assert legacy_extended["standard_complete"] and not legacy_extended["extended_complete"]
    assert legacy_extended["extended_cases_completed"] == 20
