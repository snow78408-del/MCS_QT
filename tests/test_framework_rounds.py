from __future__ import annotations

import numpy as np
import pytest

from backend.pid_control.model_library import chip_specialization as cs
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from test_chip_specialization import capture
from tools.benchmark_framework_rounds import cached_features, private_split, summarize
from tools.benchmark_framework_rounds import evaluate_case


def test_repeated_private_splits_are_reproducible_disjoint_and_paired():
    records=[capture('chip',f'c{i}') for i in range(6)]
    a=private_split(records,11);b=private_split(records,11)
    assert [s.sequence_id for s in a['adaptation']]==[s.sequence_id for s in b['adaptation']]
    names=[s.source_session for s in [*a['adaptation'],*a['validation'],a['query'],*a['unused']]]
    assert len(names)==len(set(names))==6
    assert a['query'].source_session not in [s.source_session for s in a['adaptation'][:1]]
    with pytest.raises(ValueError):private_split(records[:3],11)


def test_feature_cache_preserves_values_readonly_and_restores_original_function():
    s=capture('chip','a');spec=DynamicsSpec()
    original=cs.trajectory_features;expected=original(s,30,spec,known_through_s=0)
    with cached_features() as cache:
        np.testing.assert_array_equal(cs.trajectory_features(s,30,spec,known_through_s=0),expected)
        assert len(cache)==1
        assert not cs.trajectory_features(s,30,spec,known_through_s=0).flags.writeable
    assert cs.trajectory_features is original


def test_summary_balances_chip_tasks_instead_of_repeated_captures():
    def row(chip,error):
        return dict(chip=chip,query_log_mse=error,local_log_mse=1.,hold_log_mse=1.,
                    adaptation_fitted=True,supported_pipeline_log_mse=1.,
                    supported_query_log_mse=None,supported_hold_log_mse=None,
                    validation_passed=False,supported_windows=0,query_windows=30)
    s=summarize([row('a',4.)]*10+[row('b',0.)])
    assert s['query_log_rmse']==pytest.approx(np.sqrt(2))
    assert s['supported_query_log_rmse'] is None and s['supported_fraction']==0


def test_missing_prefix_is_a_recorded_failure_with_explicit_hold_fallback():
    from dataclasses import replace
    from test_chip_specialization import shared
    records=[capture('new',f'c{i}') for i in range(4)]
    split=private_split(records,11)
    split['adaptation']=[replace(s,lengths_px=(None,)*6+s.lengths_px[6:]) for s in split['adaptation']]
    row=evaluate_case(shared(),split,2,60.)
    assert not row['adaptation_fitted'] and row['private_version'] is None
    assert row['query_log_mse']==row['hold_log_mse']==row['supported_pipeline_log_mse']
    assert row['query_windows']==30 and not row['validation_passed']
