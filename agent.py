import numpy as np


class Agent:
    def __init__(self, rows=10, cols=10, max_steps=200,
                 epsilon=0.1, alpha=0.1, gamma=0.95):
        # Each state has four action values.
        self.q = np.zeros((rows, cols, max_steps + 1, 4))
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma

    def choose_action(self, state):
        # Explore.
        if np.random.random() < self.epsilon:
            return int(np.random.randint(4))

        # Exploit, breaking ties randomly.
        values = self.q[state]
        best_actions = np.flatnonzero(values == np.max(values))
        return int(np.random.choice(best_actions))

    def update_q_learning(self, state, action, reward, next_state, done):
        target = reward

        if not done:
            target += self.gamma * np.max(self.q[next_state])

        index = state + (action,)
        self.q[index] += self.alpha * (target - self.q[index])

    def update_sarsa(self, state, action, reward, next_state,
                     next_action, done):
        target = reward

        if not done:
            next_index = next_state + (next_action,)
            target += self.gamma * self.q[next_index]

        index = state + (action,)
        self.q[index] += self.alpha * (target - self.q[index])