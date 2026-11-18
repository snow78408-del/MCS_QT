from __future__ import annotations

import numpy as np
import pytest

from backend.pid_control.model_library.models import ResponseModel
from backend.pid_control.model_library.trend_similarity import rank_similar_trends


def prior():
    return ResponseModel("test", "historical", {"fluid": "test"}, False, (.3, .1), 30., 0.,
                         ((40., 20.), (100., 20.)), ("a",), ("s",), ("old",), ((10., 0.),))


def test_similar_shape_allows_scale_and_bias_without_admitting_control():
    q = np.array([[v, 20.] for v in range(30, 91, 10)])
    # Same historical shape with substantial scale and absolute size differences.
    from backend.pid_control.historical_adapter import flow_features
    shape = np.array([flow_features(v, False) for v in q]) @ prior().coefficients
    y = np.exp(4.7 + 2 * shape)
    result = rank_similar_trends([prior()], q, y, [0, 2, 4, 6], [1, 3, 5])
    assert result["candidate"] == prior().version
    assert result["ranking"][0]["scale"] == pytest.approx(2.)
    assert result["ranking"][0]["validation_log_rmse"] < 1e-10
    assert result["control_authorized"] is False
    assert result["dynamics_identified"] is False


def test_reversed_trend_is_not_forced_into_a_match():
    q = [[v, 20.] for v in range(30, 91, 10)]
    result = rank_similar_trends([prior()], q, np.arange(100., 93., -1), [0, 2, 4, 6], [1, 3, 5])
    assert result["candidate"] is None
    assert result["ranking"][0]["scale"] == 0


@pytest.mark.parametrize("train,test", [([0, 2, 4], [2, 3]), ([0, 0, 2], [1, 3]),
                                       ([True, 2, 4], [1, 3]), ([0, 2, 99], [1, 3])])
def test_leaking_or_invalid_splits_rejected(train, test):
    with pytest.raises(ValueError):
        rank_similar_trends([prior()], [[v, 20.] for v in range(30, 91, 10)], [70.] * 7, train, test)
