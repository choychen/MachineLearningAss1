import numpy as np
import pickle
import json
import os
from datetime import datetime


def save_training_data(rewards, cars_passed, wait_times, filename='training_data.pkl'):
    data = {
        'rewards': rewards,
        'cars_passed': cars_passed,
        'wait_times': wait_times,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(filename, 'wb') as f:
        pickle.dump(data, f)

    print(f"Training data saved to {filename}")


def load_training_data(filename='training_data.pkl'):
    if os.path.exists(filename):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        print(f"Loaded training data: {data['timestamp']}")
        return data
    else:
        print(f"File {filename} does not exist")
        return None


def export_q_table_to_json(agent, filename='q_table.json'):
    q_table_serializable = {}
    for state_str, q_values in agent.q_table.items():
        state_key = str(state_str)
        q_table_serializable[state_key] = q_values.tolist()

    data = {
        'q_table': q_table_serializable,
        'epsilon': agent.epsilon,
        'alpha': agent.alpha,
        'gamma': agent.gamma,
        'num_states': len(agent.q_table),
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Q-table exported to {filename}")


def calculate_metrics(rewards_history, window=100):
    if len(rewards_history) == 0:
        return {}

    metrics = {
        'Total episodes': len(rewards_history),
        'Total reward': sum(rewards_history),
        'Average reward': np.mean(rewards_history),
        'Reward std deviation': np.std(rewards_history),
        'Maximum reward': max(rewards_history),
        'Minimum reward': min(rewards_history),
    }

    if len(rewards_history) >= window:
        recent = rewards_history[-window:]
        metrics[f'Average reward (last {window})'] = np.mean(recent)
        metrics[f'Std deviation (last {window})'] = np.std(recent)

    if len(rewards_history) > window * 2:
        first_half = rewards_history[:window]
        second_half = rewards_history[-window:]
        improvement = (np.mean(second_half) - np.mean(first_half)) / abs(np.mean(first_half)) * 100
        metrics['Improvement'] = f"{improvement:.1f}%"

    return metrics


def print_training_summary(agent, trainer):
    print("\n" + "=" * 60)
    print("Training Summary Report")
    print("=" * 60)

    print(f"\n【Q-learning Parameters】")
    print(f"  Learning rate (α): {agent.alpha}")
    print(f"  Discount factor (γ): {agent.gamma}")
    print(f"  Final exploration rate (ε): {agent.epsilon:.3f}")
    print(f"  Q-table states: {len(agent.q_table)}")

    print(f"\n【Training Information】")
    print(f"  Training episodes: {agent.training_episodes}")
    print(f"  Total training time: {sum(trainer.training_times):.2f} seconds")

    if agent.total_rewards:
        metrics = calculate_metrics(agent.total_rewards)
        print(f"\n【Performance Metrics】")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")

    if agent.total_rewards:
        best_episode = np.argmax(agent.total_rewards)
        print(f"\n【Best Performance】")
        print(f"  Best episode: {best_episode + 1}")
        print(f"  Best reward: {agent.total_rewards[best_episode]:.2f}")
        print(f"  Corresponding vehicles passed: {trainer.episode_cars_passed[best_episode]}")
        print(f"  Corresponding average wait: {trainer.episode_avg_wait[best_episode]:.2f}s")

    print("=" * 60)


def setup_experiment_dirs():
    dirs = ['models', 'logs', 'figures', 'data']
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            print(f"Created directory: {d}")

    return {d: d for d in dirs}