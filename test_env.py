# test_env.py
import random
from environment import TrafficEnvironment

env = TrafficEnvironment()
state = env.reset()
print("The initial state:", state)
print(f"Initial queues: {[len(q) for q in env.queues]}")
print()

for i in range(10):
    action = random.randint(0, 2)
    print(f"\n--- Step {i}, Action {action} ---")
    print(f"Before step - queues: {[len(q) for q in env.queues]}")

    next_state, reward, done, info = env.step(action)

    print(f"After step - queues: {[len(q) for q in env.queues]}")
    print(f"Reported state: {next_state}")
    print(f"Reward: {reward}")

    if done:
        break