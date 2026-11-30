def train(env, agent, algorithm="q_learning", episodes=1000):
    if algorithm not in ("q_learning", "sarsa"):
        raise ValueError("Choose 'q_learning' or 'sarsa'")

    episode_rewards = []

    for episode in range(episodes):
        state = env.reset()
        action = agent.choose_action(state)
        total_reward = 0
        done = False

        while not done:
            next_state, reward, done = env.step(action)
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