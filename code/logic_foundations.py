#!/usr/bin/env python3
"""Chapter 2: parse formulas, evaluate finite models, and compute fuzzy rules."""
from pathlib import Path
from itertools import product
import json
import math
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lab_support import configure_plot_fonts, with_environment


def parse(text):
    """Fully parenthesized grammar: P | 0 | (~F) | (F & F) | (F | F) | (F -> F)."""
    text = text.strip()
    tokens = []
    pos = 0
    while pos < len(text):
        match = re.match(r'\s*(->|[()~&|]|0|[A-Z][A-Za-z0-9_]*)', text[pos:])
        if not match:
            raise ValueError(f'Invalid token at position {pos}')
        tokens.append(match[1])
        pos += match.end()
    index = 0

    def take(expected=None):
        nonlocal index
        if index >= len(tokens):
            raise ValueError('Unexpected end of formula')
        token = tokens[index]
        index += 1
        if expected is not None and token != expected:
            raise ValueError(f'Expected {expected}, found {token}')
        return token

    def formula():
        token = take()
        if token == '0':
            return ('false',)
        if re.fullmatch(r'[A-Z][A-Za-z0-9_]*', token):
            return ('atom', token)
        if token != '(':
            raise ValueError('Expected an atom, falsehood, or opening parenthesis')
        if index < len(tokens) and tokens[index] == '~':
            take('~')
            node = ('not', formula())
        else:
            left = formula()
            op = take()
            if op not in {'&', '|', '->'}:
                raise ValueError('Expected a binary connective')
            node = (op, left, formula())
        take(')')
        return node

    tree = formula()
    if index != len(tokens):
        raise ValueError('Trailing tokens after the formula')
    return tree


def evaluate(tree, valuation):
    op = tree[0]
    if op == 'atom':
        return bool(valuation[tree[1]])
    if op == 'false':
        return False
    if op == 'not':
        return not evaluate(tree[1], valuation)
    a, b = evaluate(tree[1], valuation), evaluate(tree[2], valuation)
    return {'&': a and b, '|': a or b, '->': (not a) or b}[op]


def term_value(term, model, assignment):
    kind, name, *args = term
    if kind == 'var':
        return assignment[name]
    if kind == 'const':
        return model['constants'][name]
    if kind == 'fn':
        return model['functions'][name](*(term_value(t, model, assignment) for t in args))
    raise ValueError('Unknown term kind')


def satisfies(formula, model, assignment=None):
    """Evaluate an explicit first-order syntax tree in one finite nonempty model."""
    if not model['domain']:
        raise ValueError('First-order universes must be nonempty')
    assignment = {} if assignment is None else assignment
    kind, *args = formula
    if kind == 'rel':
        name, *terms = args
        return tuple(term_value(t, model, assignment) for t in terms) in model['relations'][name]
    if kind == 'eq':
        return term_value(args[0], model, assignment) == term_value(args[1], model, assignment)
    if kind == 'not':
        return not satisfies(args[0], model, assignment)
    if kind in {'all', 'exists'}:
        variable, body = args
        values = [satisfies(body, model, {**assignment, variable: d}) for d in model['domain']]
        return all(values) if kind == 'all' else any(values)
    if kind in {'and', 'or', 'implies'}:
        a, b = [satisfies(x, model, assignment) for x in args]
        return {'and': a and b, 'or': a or b, 'implies': (not a) or b}[kind]
    if kind == 'false':
        return False
    raise ValueError('Unknown formula kind')


def grade(value, low, high):
    return min(1., max(0., (value - low) / (high - low)))


def fan_output(temperature, humidity):
    warm, humid = grade(temperature, 20., 30.), grade(humidity, .4, .8)
    alpha, beta = min(warm, humid), 1 - warm
    covered = alpha + beta > 0
    speed = (90 * alpha + 30 * beta) / (alpha + beta) if covered else 30.
    return {'warm': warm, 'humid': humid, 'alpha': alpha, 'beta': beta,
            'speed': speed, 'used_fallback': not covered}


def run():
    tree = parse('((P -> Q) & P)')
    assert tree == ('&', ('->', ('atom', 'P'), ('atom', 'Q')), ('atom', 'P'))
    implication = parse('(P -> Q)')
    mp = parse('(((P -> Q) & P) -> Q)')
    converse = parse('(((P -> Q) & Q) -> P)')
    table = []
    for p, q in product([False, True], repeat=2):
        assignment = {'P': p, 'Q': q}
        assert evaluate(mp, assignment)
        assert evaluate(implication, assignment) == ((not p) or q)
        assert evaluate(parse('(~(P & Q))'), assignment) == evaluate(parse('((~P) | (~Q))'), assignment)
        assert not evaluate(parse('(P & (~P))'), assignment)
        table.append({'P': p, 'Q': q, 'premise_conjunction': evaluate(tree, assignment),
                      'modus_ponens': evaluate(mp, assignment),
                      'affirming_consequent': evaluate(converse, assignment)})
    assert not evaluate(converse, {'P': False, 'Q': True})
    assert evaluate(parse('(~0)'), {})
    malformed = ['(P &)', '(P -> Q', 'P Q', '~P', '(P)', 'P $ Q', '']
    for text in malformed:
        try:
            parse(text)
        except ValueError:
            continue
        raise AssertionError(f'Accepted malformed input: {text!r}')

    x, y, c = ('var', 'x'), ('var', 'y'), ('const', 'c')
    relation = ('rel', 'R', x, y)
    each_some = ('all', 'x', ('exists', 'y', relation))
    one_all = ('exists', 'y', ('all', 'x', relation))
    model = {'domain': [0, 1], 'constants': {'c': 0},
             'functions': {'f': lambda value: 1 - value},
             'relations': {'R': {(0, 1), (1, 0)}}}
    assert satisfies(('rel', 'R', ('fn', 'f', c), c), model)
    assert satisfies(('rel', 'R', x, c), model, {'x': 1})
    assert not satisfies(('rel', 'R', x, c), model, {'x': 0})
    assert satisfies(each_some, model) and not satisfies(one_all, model)
    tuples = list(product([0, 1], repeat=2))
    model_table = []
    for bits in product([False, True], repeat=4):
        pairs = {pair for pair, bit in zip(tuples, bits) if bit}
        candidate = {**model, 'relations': {'R': pairs}}
        a, b = satisfies(each_some, candidate), satisfies(one_all, candidate)
        # Independent row/column calculation checks the recursive evaluator.
        assert a == all(any((i, j) in pairs for j in [0, 1]) for i in [0, 1])
        assert b == any(all((i, j) in pairs for i in [0, 1]) for j in [0, 1])
        model_table.append({'relation': sorted(pairs), 'every_has_some': a, 'one_for_all': b})
    assert sum(row['every_has_some'] for row in model_table) == 9
    assert sum(row['one_for_all'] for row in model_table) == 7
    # Capture changes meaning: at y=0, there exists z with R(y,z), but no R(y,y).
    safe = ('exists', 'z', ('rel', 'R', y, ('var', 'z')))
    captured = ('exists', 'y', ('rel', 'R', y, y))
    assert satisfies(safe, model, {'y': 0}) and not satisfies(captured, model, {'y': 0})

    grades = np.linspace(0, 1, 11)
    for a, b in product(grades, repeat=2):
        assert math.isclose(1-min(a, b), max(1-a, 1-b), abs_tol=1e-14)
        assert math.isclose(1-max(a, b), min(1-a, 1-b), abs_tol=1e-14)
        for value in grades:
            left = max(0., a+value-1) <= b+1e-12
            right = value <= min(1., 1-a+b)+1e-12
            assert left == right  # finite check of the separately proved equivalence
    worked = fan_output(26, .6)
    np.testing.assert_allclose([worked[k] for k in ['warm','humid','alpha','beta','speed']],
                               [.6, .5, .5, .4, 190/3], atol=1e-13)
    fallback = fan_output(31, .3)
    assert fallback['used_fallback'] and fallback['speed'] == 30
    boundary_checks = [fan_output(t, h) for t, h in product([20, 30], [.4, .8])]
    assert grade(20, 20, 30) == 0 and grade(30, 20, 30) == 1

    configure_plot_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), constrained_layout=True)
    for axis, xs, low, high, marked, label in [
        (axes[0], np.linspace(15, 35, 201), 20, 30, 26, r'Temperature (${}^\circ$C)'),
        (axes[1], np.linspace(0, 1, 201), .4, .8, .6, 'Relative humidity')]:
        ys = [grade(value, low, high) for value in xs]
        value = grade(marked, low, high)
        axis.plot(xs, ys, color='#327895', lw=2)
        axis.plot([xs[0], marked, marked], [value, value, 0], '--', color='#b35b2b', lw=1)
        axis.plot(marked, value, 'o', color='#b35b2b')
        axis.annotate(f'({marked:g}, {value:g})', (marked, value), xytext=(8, -19),
                      textcoords='offset points', fontsize=10)
        axis.set(xlabel=label, ylabel='Membership grade', ylim=(-.03, 1.08))
        axis.grid(alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_title('Warm')
    axes[1].set_title('Humid')
    root = Path(__file__).resolve().parents[1]
    folder = root/'book/figures/ch15'
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ['pdf', 'png']:
        fig.savefig(folder/f'fuzzy-membership.{extension}', dpi=180)
    plt.close(fig)
    result = with_environment({'status': 'passed', 'propositional_table': table,
        'malformed_inputs_rejected': malformed, 'two_element_models': model_table,
        'capture_counterexample': {'safe': True, 'captured': False},
        'fuzzy_worked_example': worked, 'uncovered_input': fallback,
        'boundary_checks': boundary_checks,
        'scope': 'Finite implementation checks; no computational proof of completeness or incompleteness.'}, __file__)
    path = root/'build/results/logic_foundations.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+'\n')
    print('PASS: grammar, valuations, 16 finite structures, capture, fuzzy identities and rule outputs')
    print(path)


if __name__ == '__main__':
    run()
