"""Tests of the uncertainty-aware safe mode (``ev_pipeline.safe_mode``)."""

from __future__ import annotations

import json

import numpy as np

from ev_pipeline.safe_mode import Request, SafeModeConfig, SafeModePolicy, UncertaintyEstimator


def _policy(**kw) -> SafeModePolicy:
    p = SafeModePolicy(SafeModeConfig(**kw))
    p.frame(0.0)
    return p


def test_confident_alarm_preempts():
    p = _policy()
    assert p.step(0.1, 1, alarm=True, score=0.9, threshold=0.45, uncertainty=0.1, env=0.0) == Request.PREEMPT


def test_uncertain_alarm_cautions_then_lapses_without_confirmation():
    p = _policy(confirm_timeout_s=2.0)
    for t in (0.1, 0.5, 0.9):
        p.frame(t)
        assert p.step(t, 1, True, 0.6, 0.45, uncertainty=0.8, env=0.0) == Request.CAUTION
    p.frame(2.5)
    assert p.step(2.5, 1, True, 0.6, 0.45, uncertainty=0.8, env=0.0) == Request.NONE


def test_confirmation_upgrades_caution():
    p = _policy()
    assert p.step(0.1, 1, True, 0.6, 0.45, 0.8, 0.0) == Request.CAUTION
    assert p.step(0.2, 1, True, 0.6, 0.45, 0.8, 0.0, confirmed=True) == Request.PREEMPT


def test_degraded_scene_requires_confirmation_and_timeout_option():
    p = _policy(confirm_timeout_s=1.0, preempt_on_timeout=True)
    assert p.step(0.1, 1, True, 0.9, 0.45, uncertainty=0.1, env=0.9) == Request.CAUTION
    p.frame(1.5)
    assert p.step(1.5, 1, True, 0.9, 0.45, uncertainty=0.1, env=0.9) == Request.PREEMPT


def test_near_miss_asks_for_confirmation_only():
    p = _policy()
    assert p.step(0.1, 1, False, 0.35, 0.45, uncertainty=0.9, env=0.0) == Request.CONFIRM
    assert p.step(0.2, 2, False, 0.05, 0.45, uncertainty=0.9, env=0.0) == Request.NONE


def test_sensor_fault_never_preempts():
    p = _policy(stale_s=0.5)
    assert p.step(2.0, 1, True, 0.99, 0.45, 0.0, 0.0) == Request.NONE
    assert p.junction_request([Request.NONE, Request.CAUTION, Request.CONFIRM]) == Request.CAUTION


def test_estimator_from_report(tmp_path):
    rep = {"combined_lr_model": {"features": ["ens_std", "ent_light", "margin", "track_gap", "env"],
                                 "coef": [5.0, 1.0, 10.0, 1.0, 1.0], "intercept": -1.0, "threshold": 0.3}}
    f = tmp_path / "r.json"
    f.write_text(json.dumps(rep))
    est = UncertaintyEstimator.from_report(f)
    sure = est(est.signals([0.9, 0.92, 0.91], [0.99, 0.99, 0.98], 1.0, 0.0))
    unsure = est(est.signals([0.1, 0.5, 0.3], [0.5, 0.5, 0.5], 0.4, 0.8))
    assert 0.0 <= sure < unsure <= 1.0
    assert np.isclose(est.signals([0.3, 0.3], [0.5, 0.5], 1.0, 0.0)[2], 0.0)
