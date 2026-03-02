# Traffic environment
import numpy as np
import random
from config import INTERSECTION_CONFIG, TRAFFIC_CONFIG, REWARD_CONFIG

class Car:
    #car class

    def __init__(self, direction, arrival_time):
        self.direction = direction
        self.arrival_time = arrival_time
        self.waiting_time = 0
        self.passed = False
        self.position = 0   # The position to road (Pixel)

    def update_waiting(self):
        if not self.passed:
            self.waiting_time += 1

    def __repr__(self):
        return f"Car(dir={self.direction}, wait={self.waiting_time})"

class TrafficEnvironment:
    # Traffic environment class
    def __init__(self):
        self.num_directions = INTERSECTION_CONFIG['num_directions']
        self.max_queue = INTERSECTION_CONFIG['max_queue_length']
        self.reset()

    def reset(self):     # To reset the environment
        self.queues = [[] for _ in range(self.num_directions)]
        self.current_green = 0
        self.green_time = 0
        self.light_state = 'green'
        self.yellow_time = 0

        self.total_cars_passed = 0
        self.total_waiting_time = 0
        self.step_count = 0

        self.queue_history = []
        self.reward_history = []

        return self._get_state()

    def _get_state(self):      # To get the current state
        queue_levels = []
        for direction in range(self.num_directions):
            queue_len = len(self.queues[direction])
            if queue_len <= 2:
                level = 0
            elif queue_len <= 5:
                level = 1
            else:
                level = 2
            queue_levels.append(level)

        if self.green_time <= 5:
            time_level = 0
        elif self.green_time <= 10:
            time_level = 1
        elif self.green_time <= 20:
            time_level = 2
        else:
            time_level = 3

        state = tuple(queue_levels + [self.current_green, time_level])
        return state

    def step(self, action):

        reward = 0
        done = False

        if action == 1 and self.light_state == 'green':
            self.light_state = 'yellow'
            self.yellow_time = 2
            reward += REWARD_CONFIG['switch_penalty']
        elif action == 2 and self.light_state == 'green':
            self.light_state = 'yellow'
            self.yellow_time = 1
            reward += REWARD_CONFIG['switch_penalty'] * 2

        if self.light_state == 'yellow':
            self.yellow_time -= 1
            if self.yellow_time <= 0:
                self.light_state = 'green'
                self.current_green = (self.current_green + 1) % self.num_directions
                self.green_time = 0

        if self.light_state == 'green':
            self.green_time += 1

            if self.green_time < INTERSECTION_CONFIG['min_green_time']:
                pass
            elif self.green_time > INTERSECTION_CONFIG['max_green_time']:

                if action != 1:
                    reward += REWARD_CONFIG['switch_penalty'] * 1.5
                    self.light_state = 'yellow'
                    self.yellow_time = 2

        self._generate_cars()

        passed_cars = self._process_car_passage()
        reward += passed_cars * REWARD_CONFIG['car_pass_reward']
        self.total_cars_passed += passed_cars

        # updating waiting time and calculate the penalty
        waiting_penalty = self._update_waiting_times()
        reward += waiting_penalty

        # check the traffic jam state
        congestion_penalty = self._check_congestion()
        reward += congestion_penalty

        # check the balance reward
        balance_bonus = self._check_balance()
        reward += balance_bonus

        # check deadlock
        if self._check_deadlock():
            reward += REWARD_CONFIG['deadlock_penalty']
            done = True

        # updating steps
        self.step_count += 1

        if self.step_count >= 3600:  # 一小时
            done = True

        self.queue_history.append([len(q) for q in self.queues])
        self.reward_history.append(reward)

        return self._get_state(), reward, done, {
            'cars_passed': passed_cars,
            'total_cars_passed': self.total_cars_passed,
            'avg_waiting_time': self._get_avg_waiting_time()
        }

    def _generate_cars(self):

        for direction in range(self.num_directions):
            prob = TRAFFIC_CONFIG['car_generation_rate']


            if self.step_count % 3600 < 1800:
                if direction in [0, 2]:
                    prob += TRAFFIC_CONFIG['car_generation_variance']

            else:
                if direction in [1, 3]:
                    prob += TRAFFIC_CONFIG['car_generation_variance']

            if random.random() < prob and len(self.queues[direction]) < self.max_queue:
                new_car = Car(direction, self.step_count)
                self.queues[direction].append(new_car)

    def _process_car_passage(self):
        passed = 0

        if self.light_state == 'green':
            queue = self.queues[self.current_green]
            if queue:
                for _ in range(min(2, len(queue))):
                    car = queue.pop(0)
                    car.passed = True
                    car.pass_time = self.step_count
                    passed += 1

        return passed

    def _update_waiting_times(self):
        total_penalty = 0

        for direction in range(self.num_directions):
            for car in self.queues[direction]:
                car.update_waiting()
                total_penalty += REWARD_CONFIG['waiting_penalty_per_car']
                self.total_waiting_time += 1

        return total_penalty

    def _check_congestion(self):
        total_penalty = 0

        for direction in range(self.num_directions):
            queue_len = len(self.queues[direction])
            if queue_len >= REWARD_CONFIG['congestion_threshold_2']:
                total_penalty += REWARD_CONFIG['congestion_penalty_2']
            elif queue_len >= REWARD_CONFIG['congestion_threshold_1']:
                total_penalty += REWARD_CONFIG['congestion_penalty_1']

        return total_penalty

    def _check_balance(self):
        waiting_times = []
        for direction in range(self.num_directions):
            if self.queues[direction]:
                avg_wait = np.mean([car.waiting_time for car in self.queues[direction]])
                waiting_times.append(avg_wait)
            else:
                waiting_times.append(0)

        if waiting_times:
            variance = np.var(waiting_times)
            if variance < 5:
                return REWARD_CONFIG['balance_bonus']

        return 0

    def _check_deadlock(self):
        congested_directions = 0
        for direction in range(self.num_directions):
            if len(self.queues[direction]) >= self.max_queue:
                congested_directions += 1

        return congested_directions >= 3

    def _get_avg_waiting_time(self):
        if self.total_cars_passed == 0:
            return 0
        return self.total_waiting_time / self.total_cars_passed

    def render_text(self):
        print(f"step: {self.step_count}")
        print(f"current green: direction{self.current_green} ({self.light_state})")
        print(
            f"length of queue: north:{len(self.queues[0])} east:{len(self.queues[1])} south:{len(self.queues[2])} west:{len(self.queues[3])}")
        print(f"total passed cars: {self.total_cars_passed}")
        print(f"average waiting time: {self._get_avg_waiting_time():.2f}")
        print("-" * 50)