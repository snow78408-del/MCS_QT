import numpy as np
import pytest

from tools.research_adaptation import classification_summary, local_tiles, perturbations
from tools.expand_sam_training import run as expand


def test_history_perturbation_preserves_time_and_original_missing_values():
    original=np.arange(30,dtype=float)+50
    original[4]=np.nan
    before=original.copy()
    variants=perturbations(original)
    assert len(variants)==11
    for value in variants.values():
        assert value.shape==(30,) and np.isnan(value[4])
    assert np.isnan(variants['missing_last_two'][-2:]).all()
    np.testing.assert_equal(original,before)
    np.testing.assert_equal(variants['noise_2.0px_seed11'],perturbations(original)['noise_2.0px_seed11'])


def test_local_tiles_do_not_drop_columns():
    strip=np.arange(24*721).reshape(24,721)
    tiles=local_tiles(strip)
    assert len(tiles)==6
    np.testing.assert_equal(np.concatenate(tiles,axis=1),strip)


def test_macro_recall_exposes_majority_collapse():
    result=classification_summary(['a','a','a','b'],['a']*4)
    assert result['correct']==3 and result['macro_recall']==.5


def test_expansion_rejects_unbounded_budget_before_output(tmp_path):
    with pytest.raises(ValueError):expand(tmp_path,tmp_path,tmp_path,tmp_path/'out',0)
    assert not (tmp_path/'out').exists()
