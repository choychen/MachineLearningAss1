import pygame
import numpy as np
import sys
from config import UI_CONFIG


class TrafficVisualizer:
    def __init__(self, width=None, height=None):
        pygame.init()

        self.width = width or 1000
        self.height = height or 700
        self.bg_color = UI_CONFIG['bg_color']
        self.road_color = UI_CONFIG['road_color']
        self.car_colors = UI_CONFIG['car_colors']
        self.fps = UI_CONFIG['fps']

        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("TrafficFlow - Traffic Signal Control")

        self.font_large = pygame.font.Font(None, 28)
        self.font_medium = pygame.font.Font(None, 22)
        self.font_small = pygame.font.Font(None, 18)

        self.clock = pygame.time.Clock()

        self.center_x = self.width // 2
        self.center_y = self.height // 2
        self.road_width = 80

        self.colors = {
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'red': (255, 0, 0),
            'green': (0, 255, 0),
            'yellow': (255, 255, 0),
            'blue': (0, 100, 255),
            'gray': (128, 128, 128),
            'dark_gray': (64, 64, 64),
        }

    def draw_road(self):
        pygame.draw.rect(self.screen, self.road_color,
                        (0, self.center_y - self.road_width // 2,
                         self.width, self.road_width))

        pygame.draw.rect(self.screen, self.road_color,
                        (self.center_x - self.road_width // 2, 0,
                         self.road_width, self.height))

        pygame.draw.line(self.screen, self.colors['white'],
                        (self.center_x, 0), (self.center_x, self.height), 2)
        pygame.draw.line(self.screen, self.colors['white'],
                        (0, self.center_y), (self.width, self.center_y), 2)

        dir_labels = ["N", "E", "S", "W"]
        positions = [
            (self.center_x, self.center_y - 40),
            (self.center_x + 40, self.center_y),
            (self.center_x, self.center_y + 40),
            (self.center_x - 40, self.center_y)
        ]

        for i, pos in enumerate(positions):
            label = self.font_small.render(dir_labels[i], True, self.colors['white'])
            self.screen.blit(label, (pos[0]-10, pos[1]-10))

    def draw_traffic_light(self, green_direction, light_state):
        light_radius = 18

        positions = [
            (self.center_x, self.center_y - 50),
            (self.center_x + 50, self.center_y),
            (self.center_x, self.center_y + 50),
            (self.center_x - 50, self.center_y),
        ]

        for i, pos in enumerate(positions):
            if light_state == 'yellow':
                color = self.colors['yellow']
            elif i == green_direction:
                color = self.colors['green']
            else:
                color = self.colors['red']

            pygame.draw.circle(self.screen, color, pos, light_radius)
            pygame.draw.circle(self.screen, self.colors['white'], pos, light_radius, 2)

    def draw_cars(self, queues):
        for direction, queue in enumerate(queues):
            for i, car in enumerate(queue):
                if car.passed:
                    continue

                if direction == 0:
                    x = self.center_x - 15 + (i % 3) * 12
                    y = self.center_y - self.road_width//2 - 20 - (i//3) * 15
                elif direction == 1:
                    x = self.center_x + self.road_width//2 + 20 + (i//3) * 15
                    y = self.center_y - 15 + (i % 3) * 12
                elif direction == 2:
                    x = self.center_x - 15 + (i % 3) * 12
                    y = self.center_y + self.road_width//2 + 20 + (i//3) * 15
                else:
                    x = self.center_x - self.road_width//2 - 20 - (i//3) * 15
                    y = self.center_y - 15 + (i % 3) * 12

                color = self.car_colors[direction]
                pygame.draw.rect(self.screen, color, (x, y, 10, 10))

    def draw_stats(self, env, agent, episode, mode='demo'):
        overlay = pygame.Surface((self.width, 100))
        overlay.set_alpha(200)
        overlay.fill((0, 0, 0))
        self.screen.blit(overlay, (0, 0))

        x_left = 15
        y = 5
        line_height = 22

        line1 = f"Mode:{mode} | Episode:{episode}"
        text1 = self.font_medium.render(line1, True, self.colors['white'])
        self.screen.blit(text1, (x_left, y))
        y += line_height

        dir_names = ["N", "E", "S", "W"]
        line2 = f"Light:{dir_names[env.current_green]} ({env.light_state}) {env.green_time}s"
        text2 = self.font_medium.render(line2, True, self.colors['white'])
        self.screen.blit(text2, (x_left, y))
        y += line_height

        line3 = f"Queue:N{len(env.queues[0])} E{len(env.queues[1])} S{len(env.queues[2])} W{len(env.queues[3])}"
        text3 = self.font_medium.render(line3, True, self.colors['white'])
        self.screen.blit(text3, (x_left, y))
        y += line_height

        line4 = f"Passed:{env.total_cars_passed} | Steps:{env.step_count}"
        text4 = self.font_medium.render(line4, True, self.colors['white'])
        self.screen.blit(text4, (x_left, y))

        x_right = self.width - 280
        y = 5

        if agent:
            line_r1 = f"ε:{agent.epsilon:.3f} α:{agent.alpha} γ:{agent.gamma}"
            text_r1 = self.font_medium.render(line_r1, True, self.colors['white'])
            self.screen.blit(text_r1, (x_right, y))
            y += line_height

            line_r2 = f"Q-table:{len(agent.q_table)}"
            text_r2 = self.font_medium.render(line_r2, True, self.colors['white'])
            self.screen.blit(text_r2, (x_right, y))
            y += line_height

        line_r3 = f"Avg Wait:{env._get_avg_waiting_time():.1f}s"
        text_r3 = self.font_medium.render(line_r3, True, self.colors['white'])
        self.screen.blit(text_r3, (x_right, y))
        y += line_height

        if env.reward_history:
            reward = env.reward_history[-1]
            color = self.colors['green'] if reward > 0 else self.colors['red']
            line_r4 = f"Reward:{reward:.2f}"
            text_r4 = self.font_medium.render(line_r4, True, color)
            self.screen.blit(text_r4, (x_right, y))

        if agent:
            action_names = ["HOLD", "SWITCH", "EMERGENCY"]
            current_action = agent.choose_action(env._get_state())
            action_text = self.font_small.render(f"Action:{action_names[current_action]}",
                                                True, self.colors['white'])
            self.screen.blit(action_text, (15, self.height - 25))

    def render(self, env, agent=None, episode=0, mode='demo'):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        self.screen.fill(self.bg_color)

        self.draw_road()
        self.draw_cars(env.queues)
        self.draw_traffic_light(env.current_green, env.light_state)
        self.draw_stats(env, agent, episode, mode)

        pygame.display.flip()
        self.clock.tick(self.fps)

    def close(self):
        pygame.quit()