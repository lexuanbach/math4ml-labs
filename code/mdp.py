#!/usr/bin/env python3
"""Chapter 12: exact policy evaluation and discounted robot value iteration."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from lab_support import with_environment


def run():
    # Axes: current state, available action, next state. Actions are state-local.
    states = ['ready', 'depleted']
    actions = [['work', 'light task'], ['idle', 'recharge']]
    transitions = np.array([[[.5, .5], [1., 0.]], [[0., 1.], [1., 0.]]])
    rewards = np.array([[3., 1.], [0., 0.]])
    gamma = .8
    np.testing.assert_allclose(transitions.sum(axis=2), 1)
    assert np.all(transitions >= 0)

    def action_values(value):
        return rewards + gamma * (transitions @ value)

    def bellman(value):
        return action_values(value).max(axis=1)

    def evaluate(policy):
        matrix = transitions[np.arange(2), policy]
        reward = rewards[np.arange(2), policy]
        return np.linalg.solve(np.eye(2) - gamma * matrix, reward)

    policies = []
    for policy_tuple in product(range(2), repeat=2):
        policy = np.array(policy_tuple)
        value = evaluate(policy)
        policies.append({'actions': [actions[s][a] for s, a in enumerate(policy)],
                         'value': value.tolist()})
    optimum = np.array([75 / 7, 60 / 7])
    np.testing.assert_allclose(evaluate([0, 0]), [5, 0])
    np.testing.assert_allclose(evaluate([0, 1]), optimum)
    np.testing.assert_allclose(bellman(optimum), optimum)
    np.testing.assert_allclose(action_values(optimum), [[75/7, 67/7], [48/7, 60/7]])
    assert all(np.all(np.array(p['value']) <= optimum + 1e-12) for p in policies)

    value = np.zeros(2)
    first_three = []
    target_error = 1e-9
    for iteration in range(1, 10001):
        value = bellman(value)
        if iteration <= 3:
            first_three.append(value.tolist())
        residual = float(np.max(np.abs(bellman(value) - value)))
        if residual <= (1 - gamma) * target_error:
            break
    else:
        raise RuntimeError('Value iteration did not meet the residual criterion.')
    np.testing.assert_allclose(first_three, [[3, 0], [4.2, 2.4], [5.64, 3.36]])
    actual_error = float(np.max(np.abs(value - optimum)))
    assert actual_error <= residual / (1 - gamma) + 1e-12
    greedy = action_values(value).argmax(axis=1)
    np.testing.assert_array_equal(greedy, [0, 1])

    # Exercise 12.21: randomize equally between ready-state actions; recharge in D.
    mixed_matrix = np.array([[.75, .25], [1., 0.]])
    mixed_value = np.linalg.solve(np.eye(2) - gamma * mixed_matrix, [2., 0.])
    np.testing.assert_allclose(mixed_value, [25/3, 20/3])
    # Exercise 12.22: distinguish a residual certificate from the exact error.
    candidate = np.array([10., 8.])
    np.testing.assert_allclose(bellman(candidate), [10.2, 8.])
    np.testing.assert_allclose(np.max(np.abs(candidate - optimum)), 5/7)

    record = {'checks': 'passed', 'states': states, 'actions': actions,
              'transition_axes': ['state', 'action', 'next_state'],
              'transitions': transitions.tolist(), 'rewards': rewards.tolist(),
              'discount': gamma, 'deterministic_policies': policies,
              'first_three_iterates': first_three, 'iterations': iteration,
              'value': value.tolist(), 'exact_optimal_value': optimum.tolist(),
              'greedy_policy': [actions[s][a] for s, a in enumerate(greedy)],
              'bellman_residual': residual, 'certified_value_error': residual/(1-gamma),
              'actual_value_error': actual_error, 'mixed_policy_value': mixed_value.tolist(),
              'scope': 'Known finite discounted model; planning, not a learned environment.'}
    out = Path(__file__).resolve().parents[1] / 'build/results'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'mdp.json').write_text(json.dumps(with_environment(record, __file__), indent=2)+'\n')
    print(json.dumps(record, indent=2))
    return record


if __name__ == '__main__':
    run()
