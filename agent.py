# To achieve the Q-Learning agent

import numpy as np
import pickle
import os
from config import QL_CONFIG

class QLearningAgent:
    def __init__(self, state_space_size, action_space_size=3):
        self.state_space_size = state_space_size
        self.action_space_size = action_space_size

        self.alpha = QL_CONFIG['alpha']
        self.gamma = QL_CONFIG['gamma']
        self.epsilon = QL_CONFIG['epsilon']
        self.epsilon_min = QL_CONFIG['epsilon_min']
        self.epsilon_decay = QL_CONFIG['epsilon_decay']
        self.q_table = {}   # Using dictionary to store Q value

        self.training_episodes = 0
        self.total_rewards = []
        self.epsilon_history = []

    def _get_q_values(self, state):
        if state not in self.q_table:
            # Initialise Q value of all actions to 0
            self.q_table[state] = np.zeros(self.action_space_size)
        return self.q_table[state]

    def choose_action(self, state):
        q_values = self._get_q_values(state)

        if np.random.random() <self.epsilon:
            action = np.random.randint(self.action_space_size)
        else:
            max_q = np.max(q_values)
            actions_with_max_q = np.where(q_values == max_q)[0]
            action = np.random.choice(actions_with_max_q)

        return action

    def learn(self, state, action, reward, next_state, done):
        current_q = self._get_q_values(state)[action]

        if done:
            target_q = reward
        else:
            next_q_values = self._get_q_values(next_state)
            target_q = reward + self.gamma * np.max(next_q_values)

        new_q = current_q + self.alpha * (target_q - current_q)
        self.q_table[state][action] = new_q
        self._decay_epsilon()

    def _decay_epsilon(self):

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def end_episode(self, episode_reward):
        self.training_episodes += 1
        self.total_rewards.append(episode_reward)
        self.epsilon_history.append(self.epsilon)


    def save_model(self, filepath = 'q_table.pkl'):

        with open(filepath, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'epsilon': self.epsilon,
                'training_episodes': self.training_episodes,
                'total_rewards': self.total_rewards
            },f)
        print(f"model is saved to {filepath}")

    def load_model(self, filepath='q_table.pkl'):
        if  os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                self.q_table = data['q_table']
                self.epsilon = data['epsilon']
                self.training_episodes = data['training_episodes']
                self.total_rewards = data['total_rewards']
            print(f"model is loading from {filepath}")
            return True
        return False

    def get_stats(self):

        if len(self.total_rewards) == 0:
            return {
                'episodes': 0,
                'avg_reward_last_100': 0,
                'epsilon': self.epsilon
            }

        last_100 = self.total_rewards[-100:] if len(self.total_rewards) >=100 else self.total_rewards

        return {
            'episodes': self.training_episodes,
            'avg_reward_last_100': np.mean(last_100),
            'epsilon': self.epsilon
        }

