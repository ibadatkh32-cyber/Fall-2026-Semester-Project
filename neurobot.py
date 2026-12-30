"""NeuroBot: a robot that learns to reach a goal while avoiding obstacles.

Install once:   pip install pygame
Run:            python neurobot.py

Keys:  SPACE pause      N new room       M moving obstacles on/off
       UP/DOWN speed    Click a square in the RIGHT room to add/remove a wall
"""
import random
import pygame

# ---------- Settings you can change ----------
COLS, ROWS = 14, 12          # size of the room in squares
WALLS = 22                   # number of fixed obstacles
MOVERS = 3                   # number of moving obstacles
EPISODES = 6000              # practice runs during training
MAX_STEPS = 120              # a run fails after this many moves

ALPHA = 0.2                  # learning rate: how fast it updates its memory
GAMMA = 0.95                 # how much it cares about future rewards

START, GOAL = (0, 0), (COLS - 1, ROWS - 1)
ACTIONS = [(0, -1), (1, 0), (0, 1), (-1, 0)]   # up, right, down, left


def sign(n):
    return (n > 0) - (n < 0)


# ---------- The virtual room ----------
class Room:
    def __init__(self, seed, moving=True):
        self.rng = random.Random(seed)
        self.moving = moving
        self.walls = set()
        # Walls never touch each other, so there are no traps to get stuck in
        for _ in range(2000):
            if len(self.walls) == WALLS:
                break
            cell = (self.rng.randrange(COLS), self.rng.randrange(ROWS))
            near = any(abs(cell[0] - x) <= 1 and abs(cell[1] - y) <= 1
                       for x, y in self.walls | {START, GOAL})
            if not near:
                self.walls.add(cell)
        free = [(x, y) for x in range(2, COLS - 2) for y in range(2, ROWS - 2)
                if (x, y) not in self.walls]
        self.movers = self.rng.sample(free, MOVERS)
        self.reset()

    def reset(self, start=START):
        self.robot = start
        self.last = 4                    # 4 means "no previous move"
        self.steps = 0
        self.hits = 0
        self.done = False
        self.success = False
        self.path = [start]

    def blocked(self, cell):
        x, y = cell
        return (not (0 <= x < COLS and 0 <= y < ROWS)
                or cell in self.walls
                or (self.moving and cell in self.movers))

    def move_obstacles(self):
        if not self.moving:
            return
        for i, (x, y) in enumerate(self.movers):
            if self.rng.random() < 0.3:
                dx, dy = self.rng.choice(ACTIONS)
                new = (x + dx, y + dy)
                if not self.blocked(new) and new not in (self.robot, GOAL, START):
                    self.movers[i] = new

    def sense(self):
        """Virtual sensors: what the robot knows right now."""
        x, y = self.robot
        near = tuple(self.blocked((x + dx, y + dy)) for dx, dy in ACTIONS)
        goal = (sign(GOAL[0] - x), sign(GOAL[1] - y))
        return near + goal + (self.last,)

    def step(self, action):
        """Try one move. Returns the reward or penalty."""
        x, y = self.robot
        dx, dy = ACTIONS[action]
        new = (x + dx, y + dy)
        self.steps += 1
        self.last = action
        if self.blocked(new):
            self.hits += 1
            reward = -10                           # penalty: collision
        else:
            before = abs(GOAL[0] - x) + abs(GOAL[1] - y)
            after = abs(GOAL[0] - new[0]) + abs(GOAL[1] - new[1])
            reward = 1 if after < before else -2   # closer is better
            if new in self.path:
                reward -= 1                        # discourage going in circles
            self.robot = new
            self.path.append(new)
        if self.robot == GOAL:
            self.done = self.success = True
            reward = 50                            # big reward: goal reached
        elif self.steps >= MAX_STEPS:
            self.done = True
        return reward


# ---------- The brain: Q-learning ----------
class Brain:
    def __init__(self, seed=1):
        self.q = {}                      # memory: situation -> score of each move
        self.rng = random.Random(seed)

    def scores(self, state):
        return self.q.get(state, [0.0] * 4)

    def choose(self, state, explore=0.0):
        if self.rng.random() < explore:
            return self.rng.randrange(4)
        values = self.scores(state)
        best = max(values)
        return self.rng.choice([a for a in range(4) if values[a] == best])

    def learn(self, state, action, reward, next_state, done):
        values = self.q.setdefault(state, [0.0] * 4)
        future = 0 if done else GAMMA * max(self.scores(next_state))
        values[action] += ALPHA * (reward + future - values[action])

    def train(self, episodes=EPISODES):
        """Practise in many random rooms. Returns success % for every 200 runs."""
        history, wins = [], 0
        for ep in range(episodes):
            room = Room(seed=self.rng.randrange(10**9))
            if ep % 2:                   # sometimes start from a random square
                cell = (self.rng.randrange(COLS), self.rng.randrange(ROWS))
                if not room.blocked(cell) and cell != GOAL:
                    room.reset(cell)
            explore = max(0.05, 1 - ep / (episodes * 0.6))
            while not room.done:
                room.move_obstacles()
                state = room.sense()
                action = self.choose(state, explore)
                reward = room.step(action)
                self.learn(state, action, reward, room.sense(), room.success)
            wins += room.success
            if (ep + 1) % 200 == 0:
                history.append(wins / 2)
                wins = 0
        return history


def evaluate(brain, rooms=500, moving=True):
    """Fair test on rooms that were never used in training."""
    wins = hits = steps = 0
    for i in range(rooms):
        room = Room(seed=-1 - i, moving=moving)
        while not room.done:
            room.move_obstacles()
            room.step(brain.choose(room.sense()))
        wins += room.success
        hits += room.hits
        steps += room.steps if room.success else 0
    return 100 * wins / rooms, hits / rooms, steps / max(wins, 1)


# ---------- The simulation dashboard ----------
CELL = 32
ROOM_W, ROOM_H = COLS * CELL, ROWS * CELL
WIDTH, HEIGHT = ROOM_W * 2 + 60, ROOM_H + 230
BG, FLOOR, LINE = (18, 22, 33), (236, 239, 244), (210, 214, 222)
DARK, ORANGE, GREEN = (60, 68, 85), (245, 130, 48), (46, 170, 100)
BLUE, WHITE, RED = (40, 110, 230), (245, 247, 250), (225, 80, 80)


def draw_room(screen, font, room, left, title, colour):
    top = 40
    screen.blit(font.render(title, True, colour), (left, 12))
    pygame.draw.rect(screen, FLOOR, (left, top, ROOM_W, ROOM_H))
    for x in range(COLS):
        for y in range(ROWS):
            rect = (left + x * CELL, top + y * CELL, CELL, CELL)
            pygame.draw.rect(screen, LINE, rect, 1)
            if (x, y) in room.walls:
                pygame.draw.rect(screen, DARK, rect)
    centre = lambda c: (left + c[0] * CELL + CELL // 2, top + c[1] * CELL + CELL // 2)
    pygame.draw.rect(screen, GREEN, (left + GOAL[0] * CELL + 4, top + GOAL[1] * CELL + 4, CELL - 8, CELL - 8))
    if len(room.path) > 1:
        pygame.draw.lines(screen, colour, False, [centre(c) for c in room.path], 3)
    if room.moving:
        for m in room.movers:
            pygame.draw.circle(screen, ORANGE, centre(m), CELL // 2 - 5)
    cx, cy = centre(room.robot)
    pygame.draw.circle(screen, colour, (cx, cy), CELL // 2 - 4)
    for dx, dy in ACTIONS:              # sensor dots: red = blocked
        blocked = room.blocked((room.robot[0] + dx, room.robot[1] + dy))
        pygame.draw.circle(screen, RED if blocked else GREEN, (cx + dx * 17, cy + dy * 17), 4)


def draw_graph(screen, font, history, left, top, w, h):
    screen.blit(font.render("Learning curve: success % during training", True, WHITE), (left, top - 22))
    pygame.draw.rect(screen, DARK, (left, top, w, h), 1)
    points = [(left + i * w / (len(history) - 1), top + h - v / 100 * h) for i, v in enumerate(history)]
    pygame.draw.lines(screen, GREEN, False, points, 2)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("NeuroBot")
    font = pygame.font.Font(None, 24)
    screen.fill(BG)
    screen.blit(font.render("NeuroBot is training, please wait...", True, WHITE), (20, 20))
    pygame.display.flip()

    smart, newbie = Brain(), Brain(seed=2)     # trained robot and untrained robot
    history = smart.train()
    rate, avg_hits, avg_steps = evaluate(smart)

    seed, moving, paused, speed = 7, True, False, 6
    stats = {"Untrained": [0, 0, 0], "Trained": [0, 0, 0]}   # runs, wins, collisions

    def new_rooms():
        return Room(seed, moving), Room(seed, moving)

    a, b = new_rooms()
    counted = [False, False]
    clock = pygame.time.Clock()
    finished_at = None
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_n, pygame.K_m):
                    if event.key == pygame.K_n:
                        seed += 1
                    else:
                        moving = not moving
                    a, b = new_rooms()
                    counted, finished_at = [False, False], None
                elif event.key == pygame.K_UP:
                    speed = min(30, speed + 2)
                elif event.key == pygame.K_DOWN:
                    speed = max(2, speed - 2)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                cell = ((mx - ROOM_W - 40) // CELL, (my - 40) // CELL)
                if 0 <= cell[0] < COLS and 0 <= cell[1] < ROWS and cell not in (b.robot, GOAL):
                    b.walls ^= {cell}

        if not paused:
            for i, (room, brain) in enumerate(((a, newbie), (b, smart))):
                if not room.done:
                    room.move_obstacles()
                    # the untrained robot has an empty memory, so it moves randomly
                    room.step(brain.choose(room.sense()))
                if room.done and not counted[i]:
                    s = stats["Untrained" if i == 0 else "Trained"]
                    s[0] += 1
                    s[1] += room.success
                    s[2] += room.hits
                    counted[i] = True
            if a.done and b.done:
                if finished_at is None:
                    finished_at = pygame.time.get_ticks()
                elif pygame.time.get_ticks() - finished_at > 1500:
                    seed += 1
                    a, b = new_rooms()
                    counted, finished_at = [False, False], None

        screen.fill(BG)
        draw_room(screen, font, a, 20, "Untrained robot", RED)
        draw_room(screen, font, b, ROOM_W + 40, "Trained NeuroBot", BLUE)
        y = ROOM_H + 55
        lines = []
        for name, room in (("Untrained", a), ("Trained", b)):
            runs, wins, hits = stats[name]
            lines.append(f"{name}: steps {room.steps}, hits {room.hits}, "
                         f"goals {wins}/{runs}, all hits {hits}")
        lines += [f"Test on 500 new rooms: success {rate:.0f}%",
                  f"Collisions per run {avg_hits:.2f}, steps to goal {avg_steps:.0f}",
                  "SPACE pause  N new room  M moving on/off",
                  "UP/DOWN speed  Click right room: add wall"]
        for i, text in enumerate(lines):
            screen.blit(font.render(text, True, WHITE), (20, y + i * 26))
        draw_graph(screen, font, history, ROOM_W + 40, ROOM_H + 80, ROOM_W, 130)
        pygame.display.flip()
        clock.tick(speed)

    pygame.quit()


if __name__ == "__main__":
    main()
