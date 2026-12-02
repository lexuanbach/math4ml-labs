#!/usr/bin/env python3
"""Chapter 15: explicit ReLU approximations, without fitting or random data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lab_support import configure_plot_fonts, with_environment


def relu_interpolant(x, knots, values):
    """One hidden layer on [0,1]; first ReLU supplies the initial slope."""
    x = np.asarray(x, dtype=float)
    knots = np.asarray(knots, dtype=float)
    values = np.asarray(values, dtype=float)
    if (knots.ndim != 1 or values.shape != knots.shape or len(knots) < 2
            or knots[0] != 0 or knots[-1] != 1 or np.any(np.diff(knots) <= 0)):
        raise ValueError('Use increasing knots from 0 to 1 with one value per knot.')
    if np.any((x < 0) | (x > 1)):
        raise ValueError('This construction is specified on [0,1].')
    slopes = np.diff(values) / np.diff(knots)
    output_weights = np.r_[slopes[0], np.diff(slopes)]
    hidden = np.maximum(x[..., None] - knots[:-1], 0)
    return values[0] + hidden @ output_weights


def ramp(x, delta):
    x = np.asarray(x, dtype=float)
    return (np.maximum(x + delta, 0) - np.maximum(x, 0)) / delta


def run():
    widths = [2, 4, 8, 16, 32]
    records = []
    grid = np.linspace(0, 1, 2001)
    for n in widths:
        knots = np.linspace(0, 1, n + 1)
        values = knots ** 2
        mids = (knots[:-1] + knots[1:]) / 2
        prediction = relu_interpolant(grid, knots, values)
        # Independent interpolation implementation checks the hinge construction.
        np.testing.assert_allclose(prediction, np.interp(grid, knots, values), atol=2e-15)
        np.testing.assert_allclose(relu_interpolant(knots, knots, values), values, atol=2e-15)
        errors = relu_interpolant(mids, knots, values) - mids ** 2
        exact_error = 1 / (4 * n * n)
        np.testing.assert_allclose(errors, exact_error, rtol=0, atol=2e-15)
        assert np.max(np.abs(prediction - grid ** 2)) <= exact_error + 2e-15
        records.append({'width': n, 'exact_uniform_error': exact_error,
                        'midpoint_max_error': float(np.max(errors)),
                        'grid_max_error': float(np.max(np.abs(prediction - grid ** 2)))})

    # General, uneven knots and nonzero intercept; independent interpolation check.
    knots = np.array([0., .13, .51, .9, 1.])
    values = np.array([2., -1., .7, .2, 3.])
    np.testing.assert_allclose(relu_interpolant(grid, knots, values),
                               np.interp(grid, knots, values), atol=1e-14)
    # The sharp affine lower bound for x^2 is attained by x - 1/8.
    np.testing.assert_allclose(np.max(np.abs(grid - 1/8 - grid**2)), 1/8)

    integral_records = []
    nodes, weights = np.polynomial.legendre.leggauss(8)
    for delta in [1., .25, .0625]:
        np.testing.assert_allclose(ramp(np.array([-delta, -delta/2, 0, .5]), delta),
                                   [0, .5, 1, 1], atol=1e-14)
        # Quadrature stays inside the transition region, avoiding the jump at 0.
        x = delta * (nodes - 1) / 2
        for p in [1, 2, 3]:
            integral = float(delta / 2 * np.dot(weights, ramp(x, delta) ** p))
            exact = delta / (p + 1)
            np.testing.assert_allclose(integral, exact, rtol=1e-13, atol=1e-15)
            integral_records.append({'delta': delta, 'p': p,
                                     'integral_error_power': integral, 'exact': exact})

    configure_plot_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    axes[0].plot(grid, grid**2, color='black', lw=1.8, label=r'Target $x^2$')
    for n, color in [(2, '#b35b2b'), (4, '#327895'), (8, '#56833d')]:
        knots = np.linspace(0, 1, n + 1)
        axes[0].plot(grid, relu_interpolant(grid, knots, knots**2),
                     color=color, label=rf'$n={n}$', lw=1.3)
    axes[0].set(xlabel=r'$x$', ylabel='Function value', title='Constructed ReLU networks')
    axes[0].legend(fontsize=9)
    exact = [r['exact_uniform_error'] for r in records]
    observed = [r['midpoint_max_error'] for r in records]
    axes[1].loglog(widths, exact, color='#327895', label=r'Exact $1/(4n^2)$')
    axes[1].loglog(widths, observed, 'o', mfc='none', color='#b35b2b',
                   label='Midpoint check')
    axes[1].set(xlabel=r'Hidden width $n$', ylabel='Maximum error',
                title='Known error, checked at its maxima')
    axes[1].set_xticks(widths, [str(n) for n in widths])
    axes[1].legend(fontsize=9)
    for axis in axes:
        axis.grid(alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
    root = Path(__file__).resolve().parents[1]
    figure_dir = root / 'book/figures/ch14'
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ['pdf', 'png']:
        fig.savefig(figure_dir / f'approximation.{suffix}', dpi=180)
    plt.close(fig)
    result = with_environment({
        'status': 'passed', 'construction': 'One hidden ReLU layer, explicit weights',
        'square_interpolants': records, 'ramp_integrals': integral_records,
        'affine_square_best_uniform_error': 1/8,
        'scope': 'Numerics check explicit examples; uniform guarantees use analytic proofs.',
    }, __file__)
    path = root / 'build/results/universal_approximation.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n')
    print('PASS: interpolation identities, exact midpoint errors, affine bound and ramp integrals')
    print(path)


if __name__ == '__main__':
    run()
