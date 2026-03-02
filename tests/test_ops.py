"""Correctness tests: every eavec function vs numpy reference."""
import numpy as np
import pytest

import eavec

DIMS = [8, 64, 384, 1536, 1537]
ATOL = 1e-4
RTOL = 1e-6  # relative tolerance for high-dim accumulation


def _rand(shape, seed=42):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.standard_normal(shape).astype(np.float32)


def _normalized(shape, seed=42):
    v = _rand(shape, seed)
    if v.ndim == 1:
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms


# ---------------------------------------------------------------------------
# Single-pair
# ---------------------------------------------------------------------------

class TestDot:
    @pytest.mark.parametrize("dim", DIMS)
    def test_vs_numpy(self, dim):
        a, b = _rand(dim, seed=1), _rand(dim, seed=2)
        got = eavec.dot(a, b)
        expected = float(np.dot(a, b))
        assert abs(got - expected) < ATOL, f"dim={dim}: {got} vs {expected}"


class TestNorm:
    @pytest.mark.parametrize("dim", DIMS)
    def test_vs_numpy(self, dim):
        a = _rand(dim)
        got = eavec.norm(a)
        expected = float(np.linalg.norm(a))
        assert abs(got - expected) < ATOL, f"dim={dim}: {got} vs {expected}"


class TestCosine:
    @pytest.mark.parametrize("dim", DIMS)
    def test_vs_numpy(self, dim):
        a, b = _rand(dim, seed=3), _rand(dim, seed=4)
        got = eavec.cosine(a, b)
        expected = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        assert abs(got - expected) < ATOL, f"dim={dim}: {got} vs {expected}"

    def test_identical_vectors(self):
        a = _normalized(384)
        assert abs(eavec.cosine(a, a) - 1.0) < ATOL

    def test_orthogonal(self):
        a = np.zeros(8, dtype=np.float32)
        b = np.zeros(8, dtype=np.float32)
        a[0] = 1.0
        b[1] = 1.0
        assert abs(eavec.cosine(a, b)) < ATOL


class TestL2Squared:
    @pytest.mark.parametrize("dim", DIMS)
    def test_vs_numpy(self, dim):
        a, b = _rand(dim, seed=5), _rand(dim, seed=6)
        got = eavec.l2_squared(a, b)
        expected = float(np.sum((a - b) ** 2))
        tol = max(ATOL, abs(expected) * RTOL)
        assert abs(got - expected) < tol, f"dim={dim}: {got} vs {expected}"

    def test_identical_is_zero(self):
        a = _rand(384)
        assert abs(eavec.l2_squared(a, a)) < ATOL


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------

class TestBatchDot:
    @pytest.mark.parametrize("dim", DIMS)
    def test_vs_numpy(self, dim):
        query = _rand(dim, seed=10)
        db = _rand((100, dim), seed=11)
        got = eavec.batch_dot(query, db)
        expected = db @ query
        np.testing.assert_allclose(got, expected, atol=ATOL)


class TestBatchCosine:
    @pytest.mark.parametrize("dim", DIMS)
    def test_vs_numpy(self, dim):
        query = _rand(dim, seed=12)
        db = _rand((100, dim), seed=13)
        got = eavec.batch_cosine(query, db)
        dots = db @ query
        db_norms = np.linalg.norm(db, axis=1)
        q_norm = np.linalg.norm(query)
        expected = dots / (db_norms * q_norm)
        np.testing.assert_allclose(got, expected, atol=ATOL)


class TestBatchL2:
    @pytest.mark.parametrize("dim", DIMS)
    def test_vs_numpy(self, dim):
        query = _rand(dim, seed=14)
        db = _rand((100, dim), seed=15)
        got = eavec.batch_l2(query, db)
        expected = np.sum((db - query[np.newaxis, :]) ** 2, axis=1)
        np.testing.assert_allclose(got, expected, atol=ATOL, rtol=RTOL)


class TestNormalize:
    @pytest.mark.parametrize("dim", DIMS)
    def test_unit_norms(self, dim):
        db = _rand((50, dim), seed=20)
        result = eavec.normalize(db)
        norms = np.linalg.norm(result, axis=1)
        np.testing.assert_allclose(norms, np.ones(50), atol=ATOL)

    def test_vs_numpy(self):
        db = _rand((50, 384), seed=21)
        got = eavec.normalize(db)
        norms = np.linalg.norm(db, axis=1, keepdims=True)
        expected = db / norms
        np.testing.assert_allclose(got, expected, atol=ATOL)


class TestThresholdFilter:
    def test_basic(self):
        scores = np.array([0.1, 0.9, 0.3, 0.8, 0.05], dtype=np.float32)
        indices = eavec.threshold_filter(scores, 0.5)
        assert set(indices.tolist()) == {1, 3}

    def test_none_above(self):
        scores = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        indices = eavec.threshold_filter(scores, 0.5)
        assert len(indices) == 0

    def test_all_above(self):
        scores = np.array([0.6, 0.7, 0.8], dtype=np.float32)
        indices = eavec.threshold_filter(scores, 0.5)
        assert set(indices.tolist()) == {0, 1, 2}


class TestTopK:
    def test_basic(self):
        scores = np.array([0.1, 0.9, 0.3, 0.8, 0.05], dtype=np.float32)
        values, indices = eavec.top_k(scores, k=2)
        assert set(indices.tolist()) == {1, 3}
        assert abs(values[0] - 0.9) < ATOL
        assert abs(values[1] - 0.8) < ATOL

    @pytest.mark.parametrize("dim", [64, 384])
    def test_vs_numpy_argsort(self, dim):
        scores = _rand(1000, seed=30)
        scores = np.abs(scores)
        k = 10
        values, indices = eavec.top_k(scores, k=k)
        np_topk = np.argsort(-scores)[:k]
        overlap = len(set(indices.tolist()) & set(np_topk.tolist()))
        assert overlap == k


# ---------------------------------------------------------------------------
# Multi-threaded
# ---------------------------------------------------------------------------

class TestMT:
    def test_batch_dot_mt_matches_st(self):
        query = _rand(384, seed=40)
        db = _rand((1000, 384), seed=41)
        st = eavec.batch_dot(query, db)
        mt = eavec.batch_dot_mt(query, db, num_threads=2)
        np.testing.assert_allclose(mt, st, atol=1e-6)

    def test_batch_cosine_mt_matches_st(self):
        query = _rand(384, seed=42)
        db = _rand((1000, 384), seed=43)
        st = eavec.batch_cosine(query, db)
        mt = eavec.batch_cosine_mt(query, db, num_threads=2)
        np.testing.assert_allclose(mt, st, atol=ATOL)

    def test_batch_l2_mt_matches_st(self):
        query = _rand(384, seed=44)
        db = _rand((1000, 384), seed=45)
        st = eavec.batch_l2(query, db)
        mt = eavec.batch_l2_mt(query, db, num_threads=2)
        np.testing.assert_allclose(mt, st, atol=ATOL)
