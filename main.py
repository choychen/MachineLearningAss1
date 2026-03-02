import argparse
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from environment import TrafficEnvironment
from agent import QLearningAgent
from visualization import TrafficVisualizer
from train import Trainer
from evaluate import Evaluator
from config import QL_CONFIG


def parse_arguments():
    parser = argparse.ArgumentParser(description='TrafficFlow - Intelligent Traffic Signal Control Simulation')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'demo', 'evaluate', 'compare'],
                        help='Operation mode: train, demo, evaluate, compare')
    parser.add_argument('--episodes', type=int, default=QL_CONFIG['episodes'],
                        help='Number of training episodes')
    parser.add_argument('--render', action='store_true', default=False,
                        help='Whether to display visualization interface')
    parser.add_argument('--render_every', type=int, default=500,
                        help='Render every N episodes (only effective when render=True)')
    parser.add_argument('--load_model', type=str, default=None,
                        help='Load existing model file')
    parser.add_argument('--save_model', type=str, default='q_table_final.pkl',
                        help='Filename to save the model')
    return parser.parse_args()


def train_mode(args):
    print("=" * 60)
    print("TRAFFICFLOW - Training Mode")
    print("=" * 60)

    if args.render:
        print(f"Visualization: ON (rendering every {args.render_every} episodes)")
    else:
        print("Visualization: OFF (fast training mode)")

    env = TrafficEnvironment()

    state_space_size = 1296

    agent = QLearningAgent(state_space_size)

    if args.load_model and os.path.exists(args.load_model):
        agent.load_model(args.load_model)
        print(f"Loaded model: {args.load_model}")

    visualizer = None
    if args.render:
        try:
            visualizer = TrafficVisualizer()
            print("Visualizer created successfully")
        except Exception as e:
            print(f"Failed to create visualizer: {e}")
            visualizer = None

    trainer = Trainer(env, agent, visualizer)

    try:
        render_freq = args.render_every if args.render else 0
        trainer.train(episodes=args.episodes, render_every=render_freq, save_every=500)

        agent.save_model(args.save_model)
        print(f"\nModel saved as: {args.save_model}")

        print("\n" + "=" * 60)
        print("Training Statistics")
        print("=" * 60)
        stats = agent.get_stats()
        print(f"Training episodes: {stats['episodes']}")
        print(f"Average reward (last 100 episodes): {stats['avg_reward_last_100']:.2f}")
        print(f"Final exploration rate: {stats['epsilon']:.3f}")
        print(f"Q-table size: {len(agent.q_table)} states")

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        agent.save_model('q_table_interrupted.pkl')
        print("Model saved as q_table_interrupted.pkl")
    finally:
        if visualizer:
            visualizer.close()
            print("Visualizer closed")


def demo_mode(args):
    print("=" * 60)
    print("TRAFFICFLOW - Demo Mode")
    print("=" * 60)

    env = TrafficEnvironment()

    visualizer = None
    if args.render:
        try:
            visualizer = TrafficVisualizer()
            print("Visualizer created successfully")
        except Exception as e:
            print(f"Failed to create visualizer: {e}")
            visualizer = None

    state_space_size = 1296
    agent = QLearningAgent(state_space_size)

    model_file = args.load_model or 'q_table_final.pkl'
    if os.path.exists(model_file):
        agent.load_model(model_file)
        print(f"Loaded model: {model_file}")

        agent.epsilon = 0.01
        print(f"Exploration rate set to: {agent.epsilon}")
    else:
        print(f"Warning: Model file {model_file} not found, using untrained agent")

    print("\nStarting demo (Press Ctrl+C to exit)...")
    print("-" * 60)

    try:
        episode = 0
        while True:
            episode += 1
            state = env.reset()
            done = False
            total_reward = 0
            step = 0

            while not done:
                action = agent.choose_action(state)

                next_state, reward, done, info = env.step(action)

                state = next_state
                total_reward += reward
                step += 1

                if visualizer:
                    visualizer.render(env, agent, episode, mode='demo')

                    import pygame
                    pygame.time.wait(50)

                if step % 100 == 0:
                    avg_wait = env._get_avg_waiting_time()
                    print(
                        f"Episode {episode} | Step {step} | Vehicles passed: {env.total_cars_passed} | Avg wait: {avg_wait:.2f}s")

            print(f"\nEpisode {episode} completed!")
            print(f"  Total reward: {total_reward:.2f}")
            print(f"  Total vehicles passed: {env.total_cars_passed}")
            print(f"  Average waiting time: {env._get_avg_waiting_time():.2f}s")
            print("-" * 40)

    except KeyboardInterrupt:
        print("\nDemo ended")
    finally:
        if visualizer:
            visualizer.close()


def evaluate_mode(args):
    print("=" * 60)
    print("TRAFFICFLOW - Evaluation Mode")
    print("=" * 60)

    env = TrafficEnvironment()
    state_space_size = 1296
    agent = QLearningAgent(state_space_size)

    model_file = args.load_model or 'q_table_final.pkl'
    if os.path.exists(model_file):
        agent.load_model(model_file)
        agent.epsilon = 0.0
        print(f"Loaded model: {model_file}")
    else:
        print(f"Error: Model file {model_file} not found")
        return

    evaluator = Evaluator(env, agent)

    results = evaluator.evaluate(num_episodes=10, render=args.render)

    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    for metric, value in results.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.2f}")
        else:
            print(f"{metric}: {value}")

    evaluator.plot_evaluation_results()


def compare_mode(args):
    print("=" * 60)
    print("TRAFFICFLOW - Comparison Mode")
    print("=" * 60)
    print("Comparing methods: Fixed-time control vs Actuated control vs Q-learning")

    evaluator = Evaluator(None, None)

    results = evaluator.compare_methods(num_episodes=20, render=args.render)

    print("\n" + "=" * 60)
    print("Comparison Results")
    print("=" * 60)

    for method, metrics in results.items():
        print(f"\n{method}:")
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.2f}")
            else:
                print(f"  {metric}: {value}")

    evaluator.plot_comparison_results(results)


def main():
    args = parse_arguments()

    print("\n")
    print("╔════════════════════════════════════════════════╗")
    print("║     TRAFFICFLOW - Intelligent Traffic Signal Control Simulation║")
    print("║        CDS524 Reinforcement Learning Assignment - Q-learning║")
    print("╚════════════════════════════════════════════════╝")
    print(f"\nOperation mode: {args.mode}")

    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'demo':
        demo_mode(args)
    elif args.mode == 'evaluate':
        evaluate_mode(args)
    elif args.mode == 'compare':
        compare_mode(args)
    else:
        print(f"Error: Unknown mode {args.mode}")


if __name__ == "__main__":
    main()