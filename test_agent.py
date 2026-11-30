import numpy as np
from agent import Agent

agent = Agent(alpha=0.1, gamma=0.95)

state = (0, 0, 200)
next_state = (0, 1, 199)
agent.q[next_state] = [2, 8, 3, 1]

# Q-learning: target = -1 + 0.95 * 8 = 6.6
agent.update_q_learning(state, 3, -1, next_state, False)
assert np.isclose(agent.q[state + (3,)], 0.66)

# Reset this entry to compare SARSA from the same starting value.
agent.q[state + (3,)] = 0

# SARSA chooses action 0: target = -1 + 0.95 * 2 = 0.9
agent.update_sarsa(state, 3, -1, next_state, 0, False)
assert np.isclose(agent.q[state + (3,)], 0.09)

# A terminal transition must ignore future Q-values.
agent.q[state + (3,)] = 0
agent.update_q_learning(state, 3, 100, next_state, True)
assert np.isclose(agent.q[state + (3,)], 10)

agent.q[state + (3,)] = 0
agent.update_sarsa(state, 3, 100, next_state, None, True)
assert np.isclose(agent.q[state + (3,)], 10)

print("All agent update checks passed.")