import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from environment import TrafficEnvironment
from agent import QLearningAgent
from config import QL_CONFIG


class Trainer:
    def __init__(self, env, agent, visualizer=None):
        self.env = env
        self.agent = agent
        self.visualizer = visualizer

        self.episode_rewards = []
        self.episode_cars_passed = []
        self.episode_avg_wait = []
        self.training_times = []

    def train(self, episodes=None, render_every=100, save_every=500):
        if episodes is None:
            episodes = QL_CONFIG['episodes']

        print(f"Starting training for {episodes} episodes...")
        start_time = time.time()

        for episode in tqdm(range(1, episodes + 1)):
            state = self.env.reset()
            done = False
            total_reward = 0
            step_count = 0

            while not done:
                action = self.agent.choose_action(state)

                next_state, reward, done, info = self.env.step(action)

                self.agent.learn(state, action, reward, next_state, done)

                state = next_state
                total_reward += reward
                step_count += 1

                if self.visualizer and episode % render_every == 0:
                    self.visualizer.render(self.env, self.agent, episode)

            self.agent.end_episode(total_reward)

            self.episode_rewards.append(total_reward)
            self.episode_cars_passed.append(self.env.total_cars_passed)
            self.episode_avg_wait.append(self.env._get_avg_waiting_time())

            if episode % 100 == 0:
                stats = self.agent.get_stats()
                print(f"\nEpisode {episode}/{episodes}")
                print(f"  Reward: {total_reward:.2f}")
                print(f"  Vehicles passed: {self.env.total_cars_passed}")
                print(f"  Average wait: {self.env._get_avg_waiting_time():.2f}s")
                print(f"  ε: {self.agent.epsilon:.3f}")
                print(f"  Avg reward (last 100): {stats['avg_reward_last_100']:.2f}")

            if episode % save_every == 0:
                self.agent.save_model(f'q_table_ep{episode}.pkl')

        training_time = time.time() - start_time
        self.training_times.append(training_time)

        print(f"\nTraining completed! Total time: {training_time:.2f} seconds")

        self.agent.save_model('q_table_final.pkl')

        self.plot_learning_curve()

    def plot_learning_curve(self):
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title('Total Reward per Episode')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')

        window = 100
        smoothed = np.convolve(self.episode_rewards,
                               np.ones(window) / window, mode='valid')
        axes[0, 0].plot(range(window - 1, len(self.episode_rewards)),
                        smoothed, 'r', linewidth=2)

        axes[0, 1].plot(self.episode_cars_passed)
        axes[0, 1].set_title('Vehicles Passed per Episode')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Vehicles')

        axes[1, 0].plot(self.episode_avg_wait)
        axes[1, 0].set_title('Average Waiting Time per Episode')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Time (s)')

        if len(self.training_times) > 0:
            axes[1, 1].bar(['Training Time'], [self.training_times[-1]])
            axes[1, 1].set_title('Total Training Time')
            axes[1, 1].set_ylabel('Time (s)')

        plt.tight_layout()
        plt.savefig('learning_curve.png', dpi=150)
        plt.show()