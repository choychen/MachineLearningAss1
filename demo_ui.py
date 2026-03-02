import pygame
import sys
from environment import TrafficEnvironment
from agent import QLearningAgent
from visualization import TrafficVisualizer


def run_demo(model_file='q_table_final.pkl'):
    print("=" * 60)
    print("UI Demo Mode - Interactive Game Display")
    print("=" * 60)

    env = TrafficEnvironment()

    agent = QLearningAgent(1296)
    try:
        agent.load_model(model_file)
        agent.epsilon = 0.0
        print(f"Loaded model: {model_file}")
    except:
        print(f"Model not found, using untrained agent")

    visualizer = TrafficVisualizer()

    clock = pygame.time.Clock()
    episode = 0

    running = True
    while running:
        episode += 1
        state = env.reset()
        done = False
        total_reward = 0
        step = 0

        print(f"\n=== Episode {episode} ===")

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    done = True
                    break
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        print("Paused... Press SPACE to continue")
                        paused = True
                        while paused:
                            for e in pygame.event.get():
                                if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                                    paused = False

            if not running:
                break

            action = agent.choose_action(state)

            next_state, reward, done, info = env.step(action)

            visualizer.render(env, agent, episode, mode='demo')

            if step % 10 == 0:
                print(f"  Step{step:3d} | Action:{action} | Reward:{reward:5.2f} | "
                      f"Queue:{env._get_state()} | Passed:{env.total_cars_passed}")

            state = next_state
            total_reward += reward
            step += 1

            clock.tick(10)

        print(f"\nEpisode {episode} completed!")
        print(f"  Total reward: {total_reward:.2f}")
        print(f"  Total vehicles passed: {env.total_cars_passed}")
        print(f"  Average waiting time: {env._get_avg_waiting_time():.2f}s")
        print("-" * 50)

        pygame.time.wait(2000)

    visualizer.close()
    print("Demo ended")


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else 'q_table_final.pkl'
    run_demo(model)