def train(env, agent, algorithm="q_learning", episodes=1000):
    if algorithm not in ("q_learning", "sarsa"):
        raise ValueError("Choose 'q_learning' or 'sarsa'")

    # The environment ends an episode after 200 moves.
    episode_limit = 200
    episode_rewards = []

    for episode in range(episodes):
        position = env.reset()
        state = (*position, episode_limit - env.steps)
        action = agent.choose_action(state)
        total_reward = 0
        done = False

        while not done:
            next_position, reward, done = env.step(action)
            next_state = (*next_position, episode_limit - env.steps)
            total_reward += reward

            if algorithm == "q_learning":
                agent.update_q_learning(
                    state, action, reward, next_state, done
                )

                if not done:
                    next_action = agent.choose_action(next_state)

            else:
                next_action = None
                if not done:
                    next_action = agent.choose_action(next_state)

                agent.update_sarsa(
                    state, action, reward, next_state,
                    next_action, done
                )

            state = next_state

            if not done:
                action = next_action

        episode_rewards.append(total_reward)

    return episode_rewards