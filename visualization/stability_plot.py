import matplotlib.pyplot as plt
import numpy as np

from algorithms.q_learning import train as train_q_learning
from algorithms.sarsa import train as train_sarsa

RUNS = 10
EPISODES = 500
WINDOW = 25

q_runs = []
sarsa_runs = []

for seed in range(RUNS):
    _, q_rewards = train_q_learning(episodes=EPISODES, seed=seed)
    _, sarsa_rewards = train_sarsa(episodes=EPISODES, seed=seed)
    q_runs.append(q_rewards)
    sarsa_runs.append(sarsa_rewards)


def moving_average(values, window):
    return np.convolve(values, np.ones(window) / window, mode="valid")


q_mean = np.mean(q_runs, axis=0)
sarsa_mean = np.mean(sarsa_runs, axis=0)

plt.plot(moving_average(q_mean, WINDOW), label="Q-Learning")
plt.plot(moving_average(sarsa_mean, WINDOW), label="SARSA")
plt.xlabel("Episode")
plt.ylabel("Mean total reward")
plt.title(f"Learning curves averaged over {RUNS} runs")
plt.legend()
plt.tight_layout()
plt.show()
