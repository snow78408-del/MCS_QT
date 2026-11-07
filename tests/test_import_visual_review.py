from copy import deepcopy

import pytest

from tools.import_visual_review import validate_review


def test_import_requires_package_identity_unique_rows_and_explicit_labels():
    package=dict(queue=[dict(id='a'),dict(id='b')])
    review=dict(source_sha256='hash',reviewer='person',rows=[
        dict(id='a',label='仅管道，无液滴',review_complete=True),
        dict(id='b',label=None,review_complete=False)])
    assert len(validate_review(review,package,'hash'))==1
    with pytest.raises(ValueError):validate_review(review,package,'other')
    duplicate=deepcopy(review);duplicate['rows'][1]['id']='a'
    with pytest.raises(ValueError):validate_review(duplicate,package,'hash')
    invalid=deepcopy(review);invalid['rows'][0]['label']='model_guess'
    with pytest.raises(ValueError):validate_review(invalid,package,'hash')
    review['rows'][1].update(label='不确定',review_complete=True)
    assert len(validate_review(review,package,'hash'))==1
