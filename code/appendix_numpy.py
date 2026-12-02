#!/usr/bin/env python3
"""Executable, checked examples for Appendix B; run from any directory."""
from pathlib import Path
import json
import sys
import numpy as np


def mean_squared_error(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if y.shape != pred.shape:
        raise ValueError("target/prediction shape mismatch")
    return np.mean((pred - y) ** 2)


def main():
    y = np.array([2., 4., 6.])
    pred = np.array([3., 4., 4.])
    assert np.isclose(mean_squared_error(y, pred), 5 / 3)
    assert (pred[:, None] - y).shape == (3, 3)
    try:
        mean_squared_error(y, pred[:, None])
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched residual shapes were accepted")
    X = np.array([[1., 2.], [3., 4.], [5., 6.]])
    w = np.array([2., -1.])
    assert np.array_equal(X @ w, [0., 2., 4.])
    assert np.array_equal(X * w, [[2., -2.], [6., -4.], [10., -6.]])
    assert w.T.shape == (2,)
    assert w[:, None].shape == (2, 1)
    assert w[None, :].shape == (1, 2)
    assert np.array_equal(np.outer(w, w), [[4., -2.], [-2., 1.]])
    assert np.allclose((X - X.mean(axis=0)).mean(axis=0), 0.)
    original = X.copy()
    view = original[:, 0]
    separate = original[:, 0].copy()
    view[0] = 99.
    assert original[0, 0] == 99. and separate[0] == 1.
    A = np.array([[3., 1.], [1., 2.]])
    b = np.array([9., 8.])
    x = np.linalg.solve(A, b)
    assert np.allclose(x, [2., 3.], rtol=1e-12, atol=1e-12)
    assert np.allclose(A @ x, b, rtol=1e-12, atol=1e-12)
    t = np.array([-2., -1., 0., 1., 2.])
    y = np.array([0., 1., 1., 3., 5.])
    D = np.column_stack([np.ones(t.size), t])
    beta, residuals, rank, singular = np.linalg.lstsq(D, y, rcond=None)
    r = y - D @ beta
    assert rank == 2 and np.allclose(beta, [2., 1.2])
    assert np.isclose(r @ r, 1.6)
    assert np.allclose(D.T @ r, 0., atol=1e-12)
    X_train = np.array([[0., 4.], [2., 4.], [4., 4.]])
    X_test = np.array([[6., 7.]])
    mu = X_train.mean(axis=0)
    scale = X_train.std(axis=0, ddof=0)
    scale = np.where(scale == 0., 1., scale)
    Z_train = (X_train - mu) / scale
    Z_test = (X_test - mu) / scale
    assert np.allclose(Z_train.mean(axis=0), 0.)
    assert np.allclose(Z_test, [[np.sqrt(6), 3.]])
    rng = np.random.default_rng(20261202)
    noise = rng.normal(loc=0., scale=.5, size=100)
    order = rng.permutation(100)
    train_ids, test_ids = order[:80], order[80:]
    assert not set(train_ids) & set(test_ids)
    assert len(set(order)) == 100
    repeat = np.random.default_rng(20261202)
    assert np.array_equal(noise, repeat.normal(0., .5, 100))
    z = np.array([-1000., 0., 1000.])
    y_binary = np.array([0., 1., 1.])
    loss = np.logaddexp(0., z) - y_binary * z
    assert np.isfinite(loss).all()
    assert np.allclose(loss, [0., np.log(2.), 0.])
    scores = np.array([1000., 1001., 999.])
    weights = np.exp(scores - scores.max())
    prob = weights / weights.sum()
    assert np.isclose(prob.sum(), 1.) and (prob > 0).all()
    def objective(v):
        r = D @ v - y
        return .5 * np.mean(r ** 2)
    w0 = np.array([.5, -.25])
    grad = D.T @ (D @ w0 - y) / y.size
    assert np.allclose(grad, [-1.5, -2.9])
    errors = {}
    for h in [1e-3, 1e-4, 1e-5, 1e-6]:
        fd = np.empty_like(w0)
        for j in range(w0.size):
            direction = np.zeros_like(w0)
            direction[j] = h
            fd[j] = (objective(w0 + direction) - objective(w0 - direction)) / (2*h)
        errors[str(h)] = float(np.max(np.abs(grad-fd)))
    assert errors['1e-05'] < 1e-8
    record = dict(python=sys.version, numpy=np.__version__, checks='passed',
                  mse=5/3, coefficients=beta.tolist(), residual_sse=float(r@r),
                  transformed_test=Z_test.tolist(), stable_losses=loss.tolist(),
                  softmax=prob.tolist(), gradient=grad.tolist(),
                  finite_difference_errors=errors, split_indices=order.tolist())
    out = Path(__file__).resolve().parents[1] / 'build/results/appendix-numpy.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k: v for k, v in record.items() if k != 'split_indices'}, indent=2))


if __name__ == '__main__':
    main()
