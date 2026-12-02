#!/usr/bin/env python3
"""Chapter 10: Bayesian updating and exact inference in a finite network."""
from dataclasses import dataclass
from itertools import product, permutations
from fractions import Fraction
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from lab_support import configure_plot_fonts, with_environment

VARIABLES = ('F', 'H', 'A', 'R')
ALARM = {(0, 0): .1, (0, 1): .5, (1, 0): .8, (1, 1): .9}
NOTIFICATION = {0: .1, 1: .9}


@dataclass
class Factor:
    variables: tuple
    values: dict

    def at(self, assignment):
        return self.values[tuple(assignment[v] for v in self.variables)]

    def restrict(self, evidence):
        remaining = tuple(v for v in self.variables if v not in evidence)
        values = {}
        for key, value in self.values.items():
            assignment = dict(zip(self.variables, key))
            if all(assignment[v] == evidence[v] for v in self.variables if v in evidence):
                values[tuple(assignment[v] for v in remaining)] = value
        return Factor(remaining, values)

    def sum_out(self, variable):
        remaining = tuple(v for v in self.variables if v != variable)
        values = {}
        for key, value in self.values.items():
            assignment = dict(zip(self.variables, key))
            reduced = tuple(assignment[v] for v in remaining)
            values[reduced] = values.get(reduced, 0.) + value
        return Factor(remaining, values)


def multiply(factors):
    variables = tuple(sorted({v for f in factors for v in f.variables}))
    values = {}
    for key in product((0, 1), repeat=len(variables)):
        assignment = dict(zip(variables, key))
        values[key] = math.prod(f.at(assignment) for f in factors)
    return Factor(variables, values)


def binary_cpt(child, parents, success):
    variables = tuple(parents) + (child,)
    values = {}
    for parent_key in product((0, 1), repeat=len(parents)):
        p = success[parent_key]
        if not 0 <= p <= 1:
            raise ValueError('CPT probabilities must lie in [0,1]')
        values[parent_key + (0,)] = 1 - p
        values[parent_key + (1,)] = p
    return Factor(variables, values)


def model_factors(notification=None):
    notification = NOTIFICATION if notification is None else notification
    return [binary_cpt('F', (), {(): .2}), binary_cpt('H', (), {(): .3}),
            binary_cpt('A', ('F', 'H'), ALARM),
            binary_cpt('R', ('A',), {(a,): p for a, p in notification.items()})]


def normalize(weights):
    total = math.fsum(weights)
    if not math.isfinite(total) or total <= 0:
        raise ValueError('Evidence must have positive finite probability')
    return np.asarray(weights, dtype=float) / total, total


def validate_query(query, evidence):
    if query not in VARIABLES or query in evidence:
        raise ValueError('Query must be a known, unobserved variable')
    if any(v not in VARIABLES or x not in (0, 1) for v, x in evidence.items()):
        raise ValueError('Evidence must assign binary values to known variables')


def eliminate(query, evidence, order, factors=None):
    validate_query(query, evidence)
    hidden = set(VARIABLES) - {query} - set(evidence)
    if len(order) != len(hidden) or set(order) != hidden:
        raise ValueError('Order must contain each hidden variable exactly once')
    factors = model_factors() if factors is None else factors
    factors = [f.restrict(evidence) for f in factors]
    for variable in order:
        selected = [f for f in factors if variable in f.variables]
        factors = [f for f in factors if variable not in f.variables]
        factors.append(multiply(selected).sum_out(variable))
    result = multiply(factors)
    assert result.variables == (query,)
    return normalize([result.values[(0,)], result.values[(1,)]])


def joint_mass(assignment):
    f, h, a, r = (assignment[v] for v in VARIABLES)
    prob = lambda value, p: p if value else 1-p
    return (prob(f, .2)*prob(h, .3)*prob(a, ALARM[f, h])
            *prob(r, NOTIFICATION[a]))


def enumerate_posterior(query, evidence):
    validate_query(query, evidence)
    weights = [0., 0.]
    for values in product((0, 1), repeat=4):
        assignment = dict(zip(VARIABLES, values))
        if all(assignment[v] == value for v, value in evidence.items()):
            weights[assignment[query]] += joint_mass(assignment)
    return normalize(weights)


def conditional_joint(left, right, evidence):
    table = np.zeros((2, 2))
    for values in product((0, 1), repeat=4):
        assignment = dict(zip(VARIABLES, values))
        if all(assignment[v] == value for v, value in evidence.items()):
            table[assignment[left], assignment[right]] += joint_mass(assignment)
    return table / table.sum()


def independence_error(table):
    return float(np.max(np.abs(table-np.outer(table.sum(axis=1), table.sum(axis=0)))))


def run():
    factors = model_factors()
    np.testing.assert_allclose(sum(joint_mass(dict(zip(VARIABLES, k)))
                                  for k in product((0, 1), repeat=4)), 1.)
    for factor in factors:
        # Child is last in each input CPT; every parent row must normalize.
        for key in product((0, 1), repeat=len(factor.variables)-1):
            assert math.isclose(sum(factor.values[key+(v,)] for v in (0, 1)), 1.)
    checks = 0
    for query in VARIABLES:
        other = [v for v in VARIABLES if v != query]
        for states in product((None, 0, 1), repeat=3):
            evidence = {v: s for v, s in zip(other, states) if s is not None}
            expected, evidence_mass = enumerate_posterior(query, evidence)
            for order in permutations(v for v in other if v not in evidence):
                actual, actual_mass = eliminate(query, evidence, order)
                np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)
                assert math.isclose(actual_mass, evidence_mass, rel_tol=1e-13)
                checks += 1
    report, report_mass = eliminate('F', {'R': 1}, ('A', 'H'))
    np.testing.assert_allclose(report, [276/467, 191/467])
    assert math.isclose(report_mass, .3736)
    assert math.isclose(joint_mass(dict(F=1,H=0,A=1,R=1)), .1008)
    alarm, _ = enumerate_posterior('F', {'A': 1})
    explained, _ = enumerate_posterior('F', {'A': 1, 'H': 1})
    report_high, _ = enumerate_posterior('F', {'R': 1, 'H': 1})
    np.testing.assert_allclose([alarm[1], explained[1], report_high[1]], [83/171, 9/29, 41/141])
    errors = {'F_H': independence_error(conditional_joint('F','H',{})),
              'F_H_given_A1': independence_error(conditional_joint('F','H',{'A':1})),
              'F_H_given_R1': independence_error(conditional_joint('F','H',{'R':1}))}
    assert errors['F_H'] < 1e-14
    assert errors['F_H_given_A1'] > .01 and errors['F_H_given_R1'] > .01
    for a in (0, 1):
        err = independence_error(conditional_joint('F','R',{'A':a}))
        assert err < 1e-14
        errors[f'F_R_given_A{a}'] = err
    try:
        eliminate('F', {'R':1}, ('A','H'), model_factors({0:0.,1:0.}))
    except ValueError as exc:
        assert 'positive finite' in str(exc)
    else:
        raise AssertionError('Accepted impossible evidence')

    # Exact rational arithmetic is independent of the floating-point factor engine.
    hypotheses = [Fraction(1,4), Fraction(1,2), Fraction(3,4)]
    prior = [Fraction(1,4), Fraction(1,2), Fraction(1,4)]
    weights = [w*p*p*(1-p) for p,w in zip(hypotheses, prior)]
    evidence = sum(weights)
    posterior = [w/evidence for w in weights]
    assert evidence == Fraction(7,64)
    assert posterior == [Fraction(3,28),Fraction(4,7),Fraction(9,28)]
    sequential = prior[:]
    for observed in (1,1,0):
        sequential = [w*(p if observed else 1-p) for p,w in zip(hypotheses,sequential)]
        total = sum(sequential)
        sequential = [w/total for w in sequential]
    assert sequential == posterior
    prediction = sum(p*w for p,w in zip(hypotheses,posterior))
    assert prediction == Fraction(31,56)
    assert sum(3*w for w in weights) == Fraction(21,64)
    first_beta = (2+3,2+2)
    second_beta = (first_beta[0]+4,first_beta[1]+1)
    assert first_beta == (5,4) and second_beta == (9,5)
    learned_row = (2+3,2+1)
    assert learned_row == (5,3)
    predictive_pair = Fraction(5*6,8*9)
    assert predictive_pair == Fraction(5,12) and predictive_pair > Fraction(5,8)**2

    configure_plot_fonts()
    fig, axes = plt.subplots(1,2,figsize=(8.5,3.8),gridspec_kw={'width_ratios':[1,1.2]},
                             constrained_layout=True)
    ax = axes[0]
    positions = {'F':(.15,.82),'H':(.85,.82),'A':(.5,.47),'R':(.5,.10)}
    for start,end in [('F','A'),('H','A'),('A','R')]:
        ax.add_patch(FancyArrowPatch(positions[start],positions[end],arrowstyle='-|>',
                     mutation_scale=15,lw=1.5,shrinkA=21,shrinkB=21,color='#327895'))
    for node,(x,y) in positions.items():
        ax.add_patch(Circle((x,y),.075,facecolor='#eff6f8',edgecolor='#327895',lw=1.4))
        ax.text(x,y,f'${node}$',ha='center',va='center',fontsize=14)
    for node,label,dy in [('F','Fault',.13),('H','High load',.13),('A','Alarm',.12)]:
        x,y=positions[node]; ax.text(x,y+dy,label,ha='center',fontsize=10)
    ax.text(.64,.1,'Notification',va='center',fontsize=10)
    ax.set(xlim=(-.05,1.05),ylim=(-.05,1.08),aspect='equal',title='Specified dependencies')
    ax.axis('off')
    ax = axes[1]
    values = [.2,report[1],alarm[1],explained[1]]
    bars=ax.bar(range(4),values,color=['#8899a6','#327895','#327895','#b35b2b'],width=.62)
    ax.set_xticks(range(4),['None',r'$R=1$',r'$A=1$',r'$A=1$'+'\n'+r'$H=1$'])
    ax.set(xlabel='Observed evidence',ylabel='Posterior fault probability',ylim=(0,.60),
           title='Evidence changes the answer')
    for bar,value in zip(bars,values):
        ax.text(bar.get_x()+bar.get_width()/2,value+.014,f'{value:.3f}',ha='center',fontsize=10)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    root=Path(__file__).resolve().parents[1]
    folder=root/'book/figures/ch10';folder.mkdir(parents=True,exist_ok=True)
    for extension in ['pdf','png']:fig.savefig(folder/f'bayesian-network.{extension}',dpi=180)
    plt.close(fig)
    record=with_environment({'status':'passed','joint_normalized':True,
      'single_variable_queries':108,'elimination_order_comparisons':checks,
      'notification_probability':report_mass,'fault_given_notification':report.tolist(),
      'fault_given_alarm':float(alarm[1]),'fault_given_alarm_and_load':float(explained[1]),
      'fault_given_notification_and_load':float(report_high[1]),
      'conditional_independence_errors':errors,'impossible_evidence_rejected':True,
      'discrete_posterior':[str(w) for w in posterior],'ordered_evidence':str(evidence),
      'predictive_success':str(prediction),'sequential_matches_batch':True,
      'beta_batch_posteriors':[first_beta,second_beta], 'learned_row_posterior':learned_row,
      'two_future_alarms':str(predictive_pair),
      'scope':'Exact finite-model inference up to floating-point rounding, plus rational Bayesian updates; no empirical causal validation.'},__file__)
    path=root/'build/results/bayesian_networks.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(record,indent=2)+'\n')
    print(f'PASS: 108 queries, {checks} elimination-order comparisons, independence, sequential updating, and impossible evidence')


if __name__ == '__main__':
    run()
