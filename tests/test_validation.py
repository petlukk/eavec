"""Input validation tests: dtype, shape, dimension mismatch, edge cases."""
import numpy as np
import pytest

import eavec


class TestDtypeErrors:
    def test_dot_float64(self):
        a = np.zeros(8, dtype=np.float64)
        b = np.zeros(8, dtype=np.float32)
        with pytest.raises(TypeError, match="float32"):
            eavec.dot(a, b)

    def test_batch_dot_int32(self):
        q = np.zeros(8, dtype=np.int32)
        db = np.zeros((10, 8), dtype=np.float32)
        with pytest.raises(TypeError, match="float32"):
            eavec.batch_dot(q, db)

    def test_batch_dot_db_float64(self):
        q = np.zeros(8, dtype=np.float32)
        db = np.zeros((10, 8), dtype=np.float64)
        with pytest.raises(TypeError, match="float32"):
            eavec.batch_dot(q, db)


class TestShapeErrors:
    def test_dot_2d(self):
        a = np.zeros((2, 4), dtype=np.float32)
        b = np.zeros(8, dtype=np.float32)
        with pytest.raises(ValueError, match="1D"):
            eavec.dot(a, b)

    def test_norm_2d(self):
        a = np.zeros((2, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="1D"):
            eavec.norm(a)

    def test_batch_dot_query_2d(self):
        q = np.zeros((2, 4), dtype=np.float32)
        db = np.zeros((10, 8), dtype=np.float32)
        with pytest.raises(ValueError, match="1D"):
            eavec.batch_dot(q, db)

    def test_batch_dot_db_1d(self):
        q = np.zeros(8, dtype=np.float32)
        db = np.zeros(80, dtype=np.float32)
        with pytest.raises(ValueError, match="2D"):
            eavec.batch_dot(q, db)

    def test_normalize_1d(self):
        db = np.zeros(8, dtype=np.float32)
        with pytest.raises(ValueError, match="2D"):
            eavec.normalize(db)


class TestDimMismatch:
    def test_dot_different_lengths(self):
        a = np.zeros(8, dtype=np.float32)
        b = np.zeros(16, dtype=np.float32)
        with pytest.raises(ValueError, match="mismatch"):
            eavec.dot(a, b)

    def test_cosine_different_lengths(self):
        a = np.zeros(8, dtype=np.float32)
        b = np.zeros(16, dtype=np.float32)
        with pytest.raises(ValueError, match="mismatch"):
            eavec.cosine(a, b)

    def test_batch_dot_dim_mismatch(self):
        q = np.zeros(8, dtype=np.float32)
        db = np.zeros((10, 16), dtype=np.float32)
        with pytest.raises(ValueError, match="mismatch"):
            eavec.batch_dot(q, db)


class TestTopKEdgeCases:
    def test_k_zero(self):
        scores = np.array([0.1, 0.2], dtype=np.float32)
        with pytest.raises(ValueError, match="positive"):
            eavec.top_k(scores, k=0)

    def test_k_negative(self):
        scores = np.array([0.1, 0.2], dtype=np.float32)
        with pytest.raises(ValueError, match="positive"):
            eavec.top_k(scores, k=-1)

    def test_k_exceeds_n(self):
        scores = np.array([0.1, 0.2], dtype=np.float32)
        with pytest.raises(ValueError, match="exceeds"):
            eavec.top_k(scores, k=5)


class TestNonContiguous:
    def test_dot_non_contiguous(self):
        """Non-contiguous arrays should be handled (copied internally)."""
        a_full = np.random.rand(16).astype(np.float32)
        a = a_full[::2]  # non-contiguous
        b = np.random.rand(8).astype(np.float32)
        assert not a.flags["C_CONTIGUOUS"]
        result = eavec.dot(a, b)
        expected = float(np.dot(a, b))
        assert abs(result - expected) < 1e-4

    def test_batch_cosine_non_contiguous(self):
        """Non-contiguous db should be handled."""
        db_full = np.random.rand(20, 16).astype(np.float32)
        db = db_full[:, ::2]  # non-contiguous
        q = np.random.rand(8).astype(np.float32)
        assert not db.flags["C_CONTIGUOUS"]
        result = eavec.batch_cosine(q, db)
        assert result.shape == (20,)
