import unittest

import numpy as np

from algorithms.q_learning import train as train_q_learning
from algorithms.sarsa import train as train_sarsa
from env.grid_world import GridWorld


class GridWorldTests(unittest.TestCase):
    def test_goal_transition_is_terminal(self):
        env = GridWorld()
        env.state = (2, 2)

        next_state, reward, done = env.step(3)

        self.assertEqual(next_state, (2, 3))
        self.assertEqual(reward, 10)
        self.assertTrue(done)

    def test_obstacle_transition_is_terminal(self):
        env = GridWorld()
        env.state = (0, 2)

        next_state, reward, done = env.step(3)

        self.assertEqual(next_state, (0, 3))
        self.assertEqual(reward, -10)
        self.assertTrue(done)


class LearningAlgorithmTests(unittest.TestCase):
    def test_q_learning_is_reproducible(self):
        q1, rewards1 = train_q_learning(episodes=50, seed=7)
        q2, rewards2 = train_q_learning(episodes=50, seed=7)

        self.assertEqual(q1.shape, (12, 4))
        self.assertEqual(len(rewards1), 50)
        np.testing.assert_array_equal(q1, q2)
        self.assertEqual(rewards1, rewards2)

    def test_sarsa_is_reproducible(self):
        q1, rewards1 = train_sarsa(episodes=50, seed=11)
        q2, rewards2 = train_sarsa(episodes=50, seed=11)

        self.assertEqual(q1.shape, (12, 4))
        self.assertEqual(len(rewards1), 50)
        np.testing.assert_array_equal(q1, q2)
        self.assertEqual(rewards1, rewards2)


if __name__ == "__main__":
    unittest.main()
