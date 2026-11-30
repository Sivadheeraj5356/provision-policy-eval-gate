"""Tests for policy_eval. Runs under pytest or standalone: python test_policy_eval.py"""

import json
import os
import tempfile

import policy_eval as pe

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "episodes.json")


def make_ep(eid="ep-t", modality="rgb", steps=10, success=True, violations=None):
    return {
        "episode_id": eid,
        "modality": modality,
        "steps": steps,
        "success": success,
        "violations": violations if violations is not None else [],
    }


def test_validate_accepts_well_formed_episode():
    pe.validate_episode(make_ep())


def test_validate_rejects_missing_field():
    ep = make_ep()
    del ep["steps"]
    try:
        pe.validate_episode(ep)
        raise AssertionError("expected ValueError")
    except ValueError as err:
        assert "steps" in str(err)


def test_validate_rejects_negative_steps():
    try:
        pe.validate_episode(make_ep(steps=-3))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_validate_rejects_non_bool_success():
    try:
        pe.validate_episode(make_ep(success="yes"))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_success_rate_basic():
    eps = [make_ep(success=True), make_ep(success=False)]
    assert pe.success_rate(eps) == 0.5


def test_success_rate_empty_is_zero():
    assert pe.success_rate([]) == 0.0


def test_mean_horizon():
    eps = [make_ep(steps=10), make_ep(steps=20), make_ep(steps=60)]
    assert pe.mean_horizon(eps) == 30.0


def test_p95_horizon_uses_nearest_rank():
    eps = [make_ep(steps=s) for s in range(1, 13)]  # 1..12
    assert pe.percentile_horizon(eps, 95) == 12
    assert pe.percentile_horizon(eps, 50) == 6


def test_violation_stats_counts_episodes_and_total():
    eps = [make_ep(violations=["joint_limit", "workspace"]), make_ep(violations=["joint_limit"]), make_ep()]
    hit, total = pe.violation_stats(eps)
    assert hit == 2 and total == 3


def test_per_modality_groups_and_sorts():
    eps = [
        make_ep(eid="a", modality="rgb", success=True),
        make_ep(eid="b", modality="rgb", success=False),
        make_ep(eid="c", modality="depth", success=True, violations=["v"]),
    ]
    pm = pe.per_modality(eps)
    assert list(pm.keys()) == ["depth", "rgb"]
    assert pm["rgb"]["episodes"] == 2 and pm["rgb"]["success_rate"] == 0.5
    assert pm["depth"]["violations"] == 1


def test_gate_passes_clean_metrics():
    report = pe.evaluate([make_ep(success=True) for _ in range(10)])
    assert report["gate"]["verdict"] == "pass"
    assert report["gate"]["reasons"] == []


def test_gate_fails_on_low_success():
    eps = [make_ep(success=False) for _ in range(10)]
    report = pe.evaluate(eps)
    assert report["gate"]["verdict"] == "fail"
    assert any("success_rate" in r for r in report["gate"]["reasons"])


def test_gate_fails_on_high_violation_rate():
    eps = [make_ep(success=True, violations=["v"]) for _ in range(10)]
    report = pe.evaluate(eps)
    assert report["gate"]["verdict"] == "fail"
    assert any("violation_rate" in r for r in report["gate"]["reasons"])


def test_evaluate_is_deterministic():
    eps = pe.load_episodes(FIXTURES)
    assert pe.evaluate(eps) == pe.evaluate(eps)


def test_load_episodes_roundtrip():
    eps = [make_ep(eid="x"), make_ep(eid="y", modality="proprio", steps=99)]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(eps, fh)
        path = fh.name
    try:
        loaded = pe.load_episodes(path)
        assert loaded == eps
    finally:
        os.unlink(path)


def test_fixture_report_matches_expected_shape():
    report = pe.evaluate(pe.load_episodes(FIXTURES))
    m = report["metrics"]
    assert m["episodes"] == 20
    assert set(m["per_modality"].keys()) == {"depth", "language", "proprio", "rgb"}
    assert report["gate"]["verdict"] in ("pass", "fail")


ALL_TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    failed = 0
    for fn in ALL_TESTS:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as err:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {err}")
    print(f"{len(ALL_TESTS) - failed}/{len(ALL_TESTS)} tests passed")
    raise SystemExit(1 if failed else 0)
