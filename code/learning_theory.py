#!/usr/bin/env python3
"""Chapter 10: finite label patterns, PAC bounds, and dimensionality examples.

Finite checks illustrate the analytical proofs; they do not prove the VC theorem.
"""
from pathlib import Path
from itertools import product
from fractions import Fraction
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lab_support import configure_plot_fonts, with_environment


def patterns(points, family):
    """Evaluate actual threshold/interval rules at all relevant endpoint gaps."""
    x = np.asarray(points, dtype=float)
    if x.ndim != 1 or not len(x) or not np.all(np.isfinite(x)):
        raise ValueError('Use a nonempty finite vector of points')
    if len(np.unique(x)) != len(x):
        raise ValueError('Shattering counts use distinct points')
    ordered = np.sort(x)
    gaps = np.r_[ordered[0]-1, (ordered[:-1]+ordered[1:])/2, ordered[-1]+1]
    if family == 'threshold':
        return {tuple((x >= t).astype(int)) for t in gaps}
    if family == 'interval':
        return {tuple(((x >= a) & (x <= b)).astype(int))
                for a in gaps for b in gaps if a <= b}
    raise ValueError('Unknown hypothesis family')


def consistent_threshold(sample, labels, domain_size):
    """ERM with smallest split index as tie-break; predict 1 at x >= k."""
    for k in range(domain_size+1):
        if all(int(x >= k) == y for x, y in zip(sample, labels)):
            return k
    raise ValueError('Sample is not realizable by a right-facing threshold')


def required_occupancy(side, dimension, failure):
    if not 0 < side < 1 or not isinstance(dimension, int) or dimension < 1:
        raise ValueError('Use side in (0,1) and positive integer dimension')
    if not 0 < failure < 1:
        raise ValueError('Failure probability must lie in (0,1)')
    p = side**dimension
    if p == 0:
        raise ValueError('Neighborhood mass underflows; use logarithmic arithmetic')
    return math.ceil(math.log(failure)/math.log1p(-p))


def run():
    growth = []
    for m in range(1, 9):
        # Uneven, unsorted points test that geometry, not array order, determines patterns.
        points = (np.arange(m, dtype=float)**2 + .3)[::-1]
        threshold = len(patterns(points, 'threshold'))
        interval = len(patterns(points, 'interval'))
        assert threshold == m+1
        assert interval == 1+m*(m+1)//2
        growth.append({'points':m,'threshold':threshold,'interval':interval})
    assert patterns([0.], 'threshold') == {(0,), (1,)}
    assert (1, 0) not in patterns([0., 1.], 'threshold')
    assert len(patterns([0., 1.], 'interval')) == 4
    assert (1, 0, 1) not in patterns([0., 1., 2.], 'interval')
    try:
        patterns([0., 0.], 'threshold')
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted duplicate shattering points')

    exact_failure = []
    sequence_count = 0
    for m in range(1, 7):
        failures = 0
        for sample in product(range(4), repeat=m):
            labels = [int(x >= 2) for x in sample]
            fitted = consistent_threshold(sample, labels, 4)
            # Population risk is evaluated on every point, independently of ERM.
            risk = Fraction(sum(int(x >= fitted) != int(x >= 2) for x in range(4)), 4)
            failures += risk > Fraction(1, 5)
            sequence_count += 1
        probability = Fraction(failures, 4**m)
        # Independent oracle: failure iff point 1 (the largest negative) is unseen.
        assert probability == Fraction(3, 4)**m
        bound = min(1., 5*math.exp(-m/5))
        assert float(probability) <= bound
        exact_failure.append({'sample_size':m,'failure_probability':str(probability),
                              'finite_class_bound':bound})
    try:
        consistent_threshold((0, 1), (1, 0), 2)
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted an unrealizable sample')

    realizable_size = math.ceil(math.log(2000)/.05)
    agnostic_size = math.ceil(2*math.log(4000)/.05**2)
    assert (realizable_size, agnostic_size) == (153, 6636)
    occupancy_n = required_occupancy(.2, 5, .05)
    assert occupancy_n == 9361
    p = Fraction(1, 5)**5
    # Verify the integer rounding on both sides with stable logarithms.
    assert occupancy_n*math.log1p(-float(p)) <= math.log(.05)
    assert (occupancy_n-1)*math.log1p(-float(p)) > math.log(.05)
    one_count_coverage = -math.expm1(3125*math.log1p(-float(p)))
    assert .632 < one_count_coverage < .633

    # Exact moments from expanding (U-V)^k and integrating each monomial.
    def coordinate_moment(k):
        return sum(Fraction(math.comb(k, j)*(-1)**j, (k-j+1)*(j+1))
                   for j in range(k+1))
    mean = coordinate_moment(2)
    variance = coordinate_moment(4)-mean**2
    assert mean == Fraction(1, 6) and variance == Fraction(7, 180)
    rng = np.random.default_rng(20261202)
    dimensions = [1, 2, 5, 10, 20, 50, 100]
    pairs = 20000
    simulation = []
    for d in dimensions:
        q = np.sum((rng.random((pairs,d))-rng.random((pairs,d)))**2, axis=1)
        expected_mean = d/6
        expected_variance = 7*d/180
        mean_z = (float(q.mean())-expected_mean)/math.sqrt(expected_variance/pairs)
        empirical_cv = float(q.std(ddof=1)/q.mean())
        theoretical_cv = math.sqrt(7/(5*d))
        # Numerical diagnostics with explicit tolerances, not deterministic identities.
        assert abs(mean_z) < 6
        assert abs(empirical_cv/theoretical_cv-1) < .05
        simulation.append({'dimension':d,'mean':float(q.mean()),
                           'mean_standard_errors_from_theory':mean_z,
                           'empirical_squared_distance_cv':empirical_cv,
                           'theoretical_squared_distance_cv':theoretical_cv})

    configure_plot_fonts()
    root = Path(__file__).resolve().parents[1]
    folder = root/'book/figures/ch10'
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1,2,figsize=(8.3,3.4),constrained_layout=True)
    for ax, m, family in zip(axes, [2,3], ['threshold','interval']):
        labelings = list(product((0,1), repeat=m))
        attainable = patterns(np.arange(m), family)
        for row, labeling in enumerate(labelings):
            for col, label in enumerate(labeling):
                ax.scatter(col,row,s=100,facecolor='#327895' if label else 'white',
                           edgecolor='#327895',linewidth=1.4)
            ax.text(m-.5,row,'yes' if labeling in attainable else 'missing',
                    va='center',color='#333333' if labeling in attainable else '#a84b28')
        ax.set(xlim=(-.5,m+1.1),ylim=(len(labelings)-.4,-.9),
               title='Thresholds' if family == 'threshold' else 'Intervals')
        ax.set_xticks(range(m),[f'$x_{i+1}$' for i in range(m)])
        ax.set_yticks(range(len(labelings)),[''.join(map(str,y)) for y in labelings])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.supxlabel('Ordered inputs. Filled circles denote label 1',fontsize=11)
    for ext in ['pdf','png']:fig.savefig(folder/f'shattering.{ext}',dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(8.3,3.3),constrained_layout=True)
    dims = np.arange(1,21)
    axes[0].semilogy(dims, .2**dims,color='#327895',lw=2)
    axes[0].set(xlabel='Dimension $d$',ylabel=r'Neighborhood mass $0.2^d$',
                title='Fixed side length $0.2$')
    dense_dims = np.linspace(min(dimensions), max(dimensions), 800)
    axes[1].plot(dense_dims,np.sqrt(7/(5*dense_dims)),
                 color='#327895',label=r'Exact $\sqrt{7/(5d)}$')
    axes[1].scatter(dimensions,[s['empirical_squared_distance_cv'] for s in simulation],
                    color='#a84b28',s=30,marker='x',label='20,000 independent pairs',zorder=3)
    axes[1].set(xlabel='Dimension $d$',ylabel='Relative standard deviation of $Q$',
                title='Squared Euclidean distance')
    axes[1].legend(frameon=False,fontsize=9)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.18)
    for ext in ['pdf','png']:fig.savefig(folder/f'dimensionality.{ext}',dpi=180)
    plt.close(fig)
    result = with_environment({'status':'passed','growth':growth,
        'ordered_training_sequences':sequence_count,'exact_failure':exact_failure,
        'realizable_sample_bound':realizable_size,'agnostic_sample_bound':agnostic_size,
        'neighborhood_95_percent_sample_size':occupancy_n,
        'nonempty_probability_at_expected_count_one':one_count_coverage,
        'coordinate_squared_distance_mean':str(mean),'coordinate_squared_distance_variance':str(variance),
        'seed':20261202,'independent_pairs_per_dimension':pairs,'simulation':simulation,
        'scope':'Finite enumeration and exact rational moments; seeded independent-pair simulation with six-standard-error mean and five-percent CV tolerances. No numerical proof of the general VC theorem or universal nearest-neighbor claim.'},__file__)
    path = root/'build/results/learning_theory.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(f'PASS: growth counts, {sequence_count} training sequences, PAC budgets, occupancy, exact moments and distance simulations')


if __name__ == '__main__':
    run()
