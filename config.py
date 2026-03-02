INTERSECTION_CONFIG = {
    'num_directions': 4,
    'max_queue_length': 10,
    'max_green_time': 30,
    'min_green_time': 5,
    'yellow_time': 2,
}

TRAFFIC_CONFIG = {
    'car_generation_rate': 0.3,
    'car_generation_variance': 0.1,
    'car_speed': 2,
    'car_size': 15,
}

QL_CONFIG = {
    'alpha': 0.1,
    'gamma': 0.95,
    'epsilon': 1.0,
    'epsilon_min': 0.01,
    'epsilon_decay': 0.995,
    'episodes': 5000,
    'max_steps_per_episode': 3600,
}

REWARD_CONFIG = {
    'car_pass_reward': 2.0,
    'waiting_penalty_per_car': -0.1,
    'congestion_threshold_1': 5,
    'congestion_penalty_1': -2.0,
    'congestion_threshold_2': 8,
    'congestion_penalty_2': -5.0,
    'switch_penalty': -1.0,
    'balance_bonus': 3.0,
    'deadlock_penalty': -20.0,
}

UI_CONFIG = {
    'width': 1000,
    'height': 800,
    'bg_color': (50, 50, 50),
    'road_color': (100, 100, 100),
    'car_colors': [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)],
    'light_radius': 30,
    'fps': 30,
}

EVAL_CONFIG = {
    'eval_episodes': 10,
    'comparison_methods': ['fixed_time', 'actuated', 'q_learning'],
}