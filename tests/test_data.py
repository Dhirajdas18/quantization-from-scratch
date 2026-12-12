import numpy as np
import pytest

from q8 import data

needs_data = pytest.mark.skipif(
    not data.available(), reason="Fashion-MNIST not cached; set Q8_DOWNLOAD=1 to fetch it")


@needs_data
def test_split_sizes():
    s = data.splits()
    assert [len(s[k][1]) for k in ("train", "val", "test")] == [55_000, 5_000, 10_000]
    assert (np.bincount(s["val"][1], minlength=10) == 500).all()
    tr, va = data.split_indices()
    assert len(np.intersect1d(tr, va)) == 0
    assert len(np.union1d(tr, va)) == 60_000
    tr2, va2 = data.split_indices()
    assert (tr == tr2).all() and (va == va2).all()


@needs_data
def test_pixels_in_unit_range():
    X, _ = data.splits()["val"]
    assert X.dtype == np.float32 and X.min() == 0.0 and X.max() == 1.0


def test_sha256_pinned(tmp_path):
    bad = tmp_path / "x.gz"
    bad.write_bytes(b"not the file")
    with pytest.raises(ValueError, match="SHA-256"):
        data._check(bad, "train-labels-idx1-ubyte")
