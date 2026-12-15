import numpy as np

from env.grid_world import GridWorld

NUM_STATES = 12
NUM_ACTIONS = 4


def train(
    episodes=500,
    learning_rate=0.1,
    discount_factor=0.9,
    epsilon=0.1,
    seed=42,
):
    """Train an SARSA agent and return its Q-table and episode rewards."""
    rng = np.random.default_rng(seed)
    env = GridWorld()
    q_table = np.zeros((NUM_STATES, NUM_ACTIONS), dtype=float)
    episode_rewards = []

    def state_to_index(state):
        return state[0] * env.cols + state[1]

    def choose_action(state_idx):
        if rng.random() < epsilon:
            return int(rng.integers(NUM_ACTIONS))
        return int(np.argmax(q_table[state_idx]))

    for _ in range(episodes):
        state = env.reset()
        state_idx = state_to_index(state)
        action = choose_action(state_idx)
        total_reward = 0
        done = False

        while not done:
            next_state, reward, done = env.step(action)
            next_state_idx = state_to_index(next_state)
            total_reward += reward

            if done:
                # No next action exists after reaching a terminal state.
                target = reward
            else:
                next_action = choose_action(next_state_idx)
                target = reward + discount_factor * q_table[
                    next_state_idx, next_action
                ]

            q_table[state_idx, action] += learning_rate * (
                target - q_table[state_idx, action]
            )

            if not done:
                state_idx = next_state_idx
                action = next_action

        episode_rewards.append(total_reward)

    return q_table, episode_rewards


Q, sarsa_rewards_per_episode = train()

if __name__ == "__main__":
    print("Training completed.")
    print("Learned Q-table:")
    print(Q)
