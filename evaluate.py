import numpy as np
import matplotlib.pyplot as plt
from environment import TrafficEnvironment
from agent import QLearningAgent
from config import EVAL_CONFIG, QL_CONFIG
import time


class FixedTimeController:

    def __init__(self, cycle_time=30):

        self.cycle_time = cycle_time
        self.current_green = 0
        self.time_in_phase = 0

    def choose_action(self, state, env):

        self.time_in_phase += 1

        if self.time_in_phase >= self.cycle_time:
            self.time_in_phase = 0
            self.current_green = (self.current_green + 1) % 4
            return 1

        return 0


class ActuatedController:

    def __init__(self, max_green=30, min_green=5, gap_threshold=2):

        self.max_green = max_green
        self.min_green = min_green
        self.gap_threshold = gap_threshold
        self.time_in_phase = 0

    def choose_action(self, state, env):

        self.time_in_phase += 1

        if self.time_in_phase < self.min_green:
            return 0

        if self.time_in_phase >= self.max_green:
            self.time_in_phase = 0
            return 1

        current_queue = env.queues[env.current_green]

        # changing if no car
        if len(current_queue) == 0:
            other_directions_have_cars = any(
                len(env.queues[i]) > 0 for i in range(4) if i != env.current_green
            )

            if other_directions_have_cars:
                self.time_in_phase = 0
                return 1

        return 0


class Evaluator:

    def __init__(self, env=None, agent=None):
        self.env = env or TrafficEnvironment()
        self.agent = agent

    def evaluate(self, num_episodes=10, render=False):
        if self.agent is None:
            raise ValueError("Agent has not been initialised")

        original_epsilon = self.agent.epsilon
        self.agent.epsilon = 0.0

        all_rewards = []
        all_cars_passed = []
        all_avg_wait = []
        all_max_queue = []

        for episode in range(num_episodes):
            state = self.env.reset()
            done = False
            total_reward = 0

            while not done:
                action = self.agent.choose_action(state)
                next_state, reward, done, info = self.env.step(action)

                total_reward += reward
                state = next_state

            all_rewards.append(total_reward)
            all_cars_passed.append(self.env.total_cars_passed)
            all_avg_wait.append(self.env._get_avg_waiting_time())

            max_queue = max(len(q) for q in self.env.queues)
            all_max_queue.append(max_queue)

            if render:
                print(f"turn {episode + 1}: reward={total_reward:.2f}, "
                      f"passed={self.env.total_cars_passed}, "
                      f"average waiting={self.env._get_avg_waiting_time():.2f}s, "
                      f"max queue={max_queue}")

        self.agent.epsilon = original_epsilon

        results = {
            'average reward': np.mean(all_rewards),
            'reward standard deviation': np.std(all_rewards),
            'average passed car': np.mean(all_cars_passed),
            'average waiting time': np.mean(all_avg_wait),
            'maximum queue length': np.mean(all_max_queue),
            'waiting time standard deviation': np.std(all_avg_wait),
            'all reward': all_rewards,
            'all passed car': all_cars_passed,
            'all waiting time': all_avg_wait
        }

        return results

    def compare_methods(self, num_episodes=20, render=False):
        methods = {
            'Fixed timing control': FixedTimeController(cycle_time=30),
            'Induction control': ActuatedController(),
            'Q-learning': self.agent
        }

        results = {}

        for method_name, controller in methods.items():
            print(f"\nevaluating {method_name}...")

            all_rewards = []
            all_cars_passed = []
            all_avg_wait = []
            all_max_queue = []

            for episode in range(num_episodes):
                env = TrafficEnvironment()
                state = env.reset()
                done = False
                total_reward = 0

                if hasattr(controller, 'time_in_phase'):
                    controller.time_in_phase = 0

                while not done:
                    if method_name == 'Q-learning' and controller:
                        action = controller.choose_action(state)
                    else:
                        action = controller.choose_action(state, env)

                    next_state, reward, done, info = env.step(action)

                    total_reward += reward
                    state = next_state

                all_rewards.append(total_reward)
                all_cars_passed.append(env.total_cars_passed)
                all_avg_wait.append(env._get_avg_waiting_time())
                all_max_queue.append(max(len(q) for q in env.queues))

                if render:
                    print(f"  turn {episode + 1}: reward={total_reward:.2f}, "
                          f"passed={env.total_cars_passed}, "
                          f"average waiting={env._get_avg_waiting_time():.2f}s")

            results[method_name] = {
                'average reward': np.mean(all_rewards),
                'reward standard deviation': np.std(all_rewards),
                'average passed car': np.mean(all_cars_passed),
                'average waiting time': np.mean(all_avg_wait),
                'maximum queue length': np.mean(all_max_queue),
                'all reward': all_rewards,
                'all passed car': all_cars_passed,
                'all waiting time': all_avg_wait
            }

        return results

    def plot_evaluation_results(self):
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))


        axes[0, 0].set_title('placemat of evaluation results')
        axes[0, 0].text(0.5, 0.5, 'please run the evaluation to obtain the data first',
                        ha='center', va='center', transform=axes[0, 0].transAxes)

        plt.tight_layout()
        plt.show()

    def plot_comparison_results(self, results):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        methods = list(results.keys())
        x = np.arange(len(methods))
        width = 0.6


        avg_rewards = [results[m]['average reward'] for m in methods]
        reward_stds = [results[m]['reward standard deviation'] for m in methods]

        axes[0, 0].bar(x, avg_rewards, width, yerr=reward_stds,
                       capsize=5, color=['#FF9999', '#66B2FF', '#99FF99'])
        axes[0, 0].set_xlabel('control method')
        axes[0, 0].set_ylabel('average reward')
        axes[0, 0].set_title('comparison of average rewards of different control methods')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(methods, rotation=15)
        axes[0, 0].grid(True, alpha=0.3)

        avg_cars = [results[m]['average passed cars'] for m in methods]

        axes[0, 1].bar(x, avg_cars, width, color=['#FF9999', '#66B2FF', '#99FF99'])
        axes[0, 1].set_xlabel('control methods')
        axes[0, 1].set_ylabel('average passed cars')
        axes[0, 1].set_title('comparison of traffic efficiency of different control methods')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(methods, rotation=15)
        axes[0, 1].grid(True, alpha=0.3)

        avg_wait = [results[m]['average waiting time'] for m in methods]

        axes[1, 0].bar(x, avg_wait, width, color=['#FF9999', '#66B2FF', '#99FF99'])
        axes[1, 0].set_xlabel('control methods')
        axes[1, 0].set_ylabel('average waiting time (s)')
        axes[1, 0].set_title('comparison of waiting times of different control methods')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(methods, rotation=15)
        axes[1, 0].grid(True, alpha=0.3)


        max_queue = [results[m]['maximum queue length'] for m in methods]

        axes[1, 1].bar(x, max_queue, width, color=['#FF9999', '#66B2FF', '#99FF99'])
        axes[1, 1].set_xlabel('control methods')
        axes[1, 1].set_ylabel('maximum queue length')
        axes[1, 1].set_title('comparison of congestion levels of different control methods')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(methods, rotation=15)
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle('comparative evaluation of traffic signal control methods', fontsize=16)
        plt.tight_layout()
        plt.show()

        fig.savefig('comparison_results.png', dpi=150, bbox_inches='tight')
        print("\nThe comparison icon has been saved as  comparison_results.png")