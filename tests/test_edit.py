import math

import pytest
import torch

from edit.core import SecondMoment, case_scores, memit_delta, ngram_entropy, rome_delta, score


def _cov(d, n=500, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64) @ torch.randn(
        d, d, generator=g, dtype=torch.float64
    )
    return X.T @ X / n


def test_rome_writes_the_new_value_exactly():
    torch.manual_seed(0)
    dk, dv = 12, 5
    W, b = torch.randn(dk, dv, dtype=torch.float64), torch.randn(dv, dtype=torch.float64)
    k, v = torch.randn(dk, dtype=torch.float64), torch.randn(dv, dtype=torch.float64)
    C = _cov(dk)
    dW = rome_delta(W, b, k, v, torch.linalg.solve(C, k))
    assert torch.allclose(k @ (W + dW) + b, v, atol=1e-10)
    assert torch.linalg.matrix_rank(dW) == 1


def test_rome_leaves_c_orthogonal_keys_alone():
    torch.manual_seed(1)
    dk, dv = 10, 4
    W, k, v = torch.randn(dk, dv).double(), torch.randn(dk).double(), torch.randn(dv).double()
    C = _cov(dk, seed=1)
    cik = torch.linalg.solve(C, k)
    dW = rome_delta(W, None, k, v, cik)
    q = torch.randn(dk).double()
    q = q - (q @ cik) / (cik @ cik) * cik  # now qᵀ C⁻¹ k = 0
    assert torch.allclose(q @ (W + dW), q @ W, atol=1e-10)


def test_rome_is_the_minimum_c_norm_solution():
    torch.manual_seed(2)
    dk, dv = 8, 3
    W, k, v = torch.randn(dk, dv).double(), torch.randn(dk).double(), torch.randn(dv).double()
    C = _cov(dk, seed=2)
    dW = rome_delta(W, None, k, v, torch.linalg.solve(C, k))
    cost = lambda D: float(torch.trace(D.T @ C @ D))
    # any other solution adds a direction N with kᵀN = 0, which costs more
    for _ in range(5):
        N = torch.randn(dk, dv).double()
        N -= torch.outer(k, k @ N) / (k @ k)
        assert cost(dW + 0.1 * N) > cost(dW)


def test_memit_matches_the_normal_equations_and_interpolates():
    torch.manual_seed(3)
    n, dk, dv = 6, 20, 4
    K, R = torch.randn(n, dk).double(), torch.randn(n, dv).double()
    C = _cov(dk, seed=3)
    lam = 2.5
    dW = memit_delta(K, R, C, lam)
    # gradient of λ tr(ΔᵀCΔ) + ‖KΔ − R‖² vanishes at the solution
    grad = lam * C @ dW + K.T @ (K @ dW - R)
    assert grad.abs().max() < 1e-9
    # with a vanishing penalty and fewer edits than key dimensions, every edit is exact
    assert torch.allclose(K @ memit_delta(K, R, C, 1e-9), R, atol=1e-5)
    # a large penalty barely moves the weights
    assert memit_delta(K, R, C, 1e6).norm() < 1e-3 * dW.norm()


def test_memit_single_edit_with_small_penalty_is_rome():
    torch.manual_seed(4)
    dk, dv = 9, 3
    W, k, v = torch.randn(dk, dv).double(), torch.randn(dk).double(), torch.randn(dv).double()
    C = _cov(dk, seed=4)
    r = (v - k @ W)[None]
    a = memit_delta(k[None], r, C, 1e-8)
    b = rome_delta(W, None, k, v, torch.linalg.solve(C, k))
    assert torch.allclose(a, b, atol=1e-5)


def test_second_moment():
    X = torch.randn(3, 7, 5)
    m = SecondMoment(5)
    m.add(X[:2])
    m.add(X[2:])
    Y = X.reshape(-1, 5).double()
    assert torch.allclose(m.value(), Y.T @ Y / 21)


def test_counterfact_scores():
    s = case_scores(([1.0], [2.0]), ([1.0, 3.0], [2.0, 2.0]), ([5.0, 1.0, 1.0], [1.0, 2.0, 0.5]))
    assert s == {"efficacy": 1.0, "paraphrase": 0.5, "neighborhood": pytest.approx(2 / 3)}
    assert score(1.0, 0.5, 0.5) == pytest.approx(3 / (1 + 2 + 2))
    assert score(1.0, 0.0, 1.0) == 0.0


def test_ngram_entropy():
    assert ngram_entropy("a a a a a a") == 0.0
    t = "a b c d e"
    want = (2 / 3 * math.log2(4) + 4 / 3 * math.log2(3)) / 2
    assert ngram_entropy(t) == pytest.approx(want)
