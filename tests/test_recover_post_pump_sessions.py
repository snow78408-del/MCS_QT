from tools.recover_post_pump_sessions import bin_rows


def test_bin_coverage_and_boundaries_do_not_fill_missing():
    rows = [dict(t=i, length_px=70.) for i in range(4)]
    rows += [dict(t=i, length_px=80.) for i in range(10, 15)]
    rows += [dict(t=20, length_px=999.)]
    bins = bin_rows(rows, 30)
    assert [r['value'] for r in bins] == [None, 80., None]
    assert [r['valid_samples'] for r in bins] == [4, 5, 1]
