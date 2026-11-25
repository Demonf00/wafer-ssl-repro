"""Regression check for pandas' legacy WM-811K index compatibility."""
import pandas as pd


def test_legacy_index_pickle(tmp_path):
    frame = pd.DataFrame({"waferMap": [1, 2], "failureType": ["none", "Center"]})
    source = tmp_path / "modern.pkl"
    frame.to_pickle(source, protocol=2)
    raw = source.read_bytes()
    modern = b"cpandas.core.indexes.base\n"
    legacy = b"cpandas.indexes.base\n"
    assert modern in raw
    source.write_bytes(raw.replace(modern, legacy))
    pd.testing.assert_frame_equal(pd.read_pickle(source), frame)
