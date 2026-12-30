"""NeuroBot X: uncertainty-aware, predictive, self-correcting navigation.

Keep this file in the same folder as neurobot.py, then run:  python neurobot_x.py

Keys: SPACE pause   N new room   T trap room   UP/DOWN speed
      1 active looking   2 prediction   3 memory   4 learn from mistakes   5 safety layer
      E run the experiment (results print in the terminal)
"""
import random
import sys

import pygame

from neurobot import ACTIONS, ALPHA, COLS, GAMMA, GOAL, ROWS, START, Brain, Room, sign

NOISE = 0.12            # chance that one sensor reading is wrong
RANGE = 3               # how far the virtual LiDAR sees
MOVERS = 5
MAX_STEPS = 160
NAMES = ["Up", "Right", "Down", "Left"]
MODULES = ["Active looking", "Prediction", "Episodic memory", "Counterfactual", "Safety layer"]


def inside(c):
    return 0 <= c[0] < COLS and 0 <= c[1] < ROWS


def add(c, d):
    return (c[0] + d[0], c[1] + d[1])


# ---------- The world: obstacles patrol in straight lines and bounce ----------
class World:
    def __init__(self, seed, trap=False):
        base = Room(seed, moving=False)
        self.rng = random.Random(seed + 99)
        self.walls = set(base.walls)
        if trap:                       # a U-shaped wall that faces the robot
            self.walls |= {(x, 7) for x in range(4, 10)} | {(9, y) for y in range(3, 8)}
            self.walls |= {(x, 3) for x in range(5, 10)}
        free = [(x, y) for x in range(2, COLS - 1) for y in range(2, ROWS - 1)
                if (x, y) not in self.walls and (x, y) != GOAL]
        self.movers = [[p, self.rng.choice(ACTIONS)] for p in self.rng.sample(free, MOVERS)]
        self.robot = START

    def occupied(self, c):
        return not inside(c) or c in self.walls or any(c == m[0] for m in self.movers)

    def read(self, c):
        """One noisy sensor reading of one square."""
        truth = self.occupied(c)
        return truth if self.rng.random() > NOISE else not truth

    def move_obstacles(self, robot_before):
        """Obstacles move at the same time as the robot. Returns True if one hits it."""
        hit = False
        for m in self.movers:
            pos, vel = m
            if self.rng.random() < 0.3:          # sometimes it just pauses
                continue
            new = add(pos, vel)
            if self.occupied(new) or new in (GOAL, START):
                m[1] = (-vel[0], -vel[1])        # bounce
                continue
            if new == self.robot or (pos == self.robot and new == robot_before):
                hit = True
                m[1] = (-vel[0], -vel[1])
                continue
            m[0] = new
        return hit


# ---------- The agent: six modules around the Q-learning brain ----------
class Agent:
    def __init__(self, brain, world, on):
        self.brain, self.world, self.on = brain, world, list(on)
        self.belief = {}                 # square -> chance that it is occupied
        self.visits = {}                 # episodic memory
        self.bad = {}                    # (square, move) -> past mistakes
        self.last = 4
        self.steps = self.hits = self.looks = self.waits = 0
        self.done = self.success = False
        self.path = [START]
        self.thoughts = []
        self.predicted = set()

    # 1 + 3. Perception and uncertainty
    def look(self, c, times=1):
        if not inside(c):
            self.belief[c] = 1.0
            return
        p = self.belief.get(c, 0.2)
        for _ in range(times):
            seen = self.world.read(c)
            like_occ = 1 - NOISE if seen else NOISE
            p = like_occ * p / (like_occ * p + (1 - like_occ) * (1 - p))
            p = min(0.99, max(0.01, p))
        self.belief[c] = p

    def sense(self):
        for c in self.belief:            # old information becomes less certain
            self.belief[c] += 0.25 * (0.2 - self.belief[c])
        x, y = self.world.robot
        for dx in range(-RANGE, RANGE + 1):
            for dy in range(-RANGE, RANGE + 1):
                if 0 < abs(dx) + abs(dy) <= RANGE:
                    self.look((x + dx, y + dy))
        if self.on[0]:                   # active perception: look again when unsure
            for d in ACTIONS:
                c = add(self.world.robot, d)
                extra = 0
                while inside(c) and 0.1 < self.belief[c] < 0.9 and extra < 3:
                    self.look(c)
                    extra += 1
                self.looks += extra

    def state(self):
        x, y = self.world.robot
        near = tuple(self.belief.get(add((x, y), d), 1.0) > 0.5 for d in ACTIONS)
        return near + (sign(GOAL[0] - x), sign(GOAL[1] - y), self.last)

    # 2. Prediction: a motion tracker reports nearby obstacles and their heading
    def predict(self):
        self.predicted = set()
        if not self.on[1]:
            return
        x, y = self.world.robot
        for pos, vel in self.world.movers:
            if abs(pos[0] - x) + abs(pos[1] - y) <= RANGE:
                new = add(pos, vel)
                self.predicted.add(pos if self.belief.get(new, 1.0) > 0.8 else new)

    def step(self):
        if self.done:
            return
        here = self.world.robot
        self.sense()
        self.predict()
        state = self.state()
        q = self.brain.scores(state)
        self.thoughts, choices = [], []
        for a, d in enumerate(ACTIONS):
            c = add(here, d)
            p = self.belief.get(c, 1.0)
            score, note = q[a], "ok"
            if self.on[2]:               # 4. memory: avoid circles and old mistakes
                score -= 4 * self.visits.get(c, 0) + 6 * self.bad.get((here, a), 0)
                if self.visits.get(c, 0):
                    note = "been there"
            # 6. safety layer
            if not inside(c):
                note, safe = "edge", False
            elif self.on[4] and p > 0.5:
                note, safe = f"rejected: blocked {p:.0%}", False
            elif self.on[4] and c in self.predicted and c != GOAL:
                note, safe = "rejected: obstacle coming", False
            else:
                safe = True
            if safe:
                choices.append((score, a))
            self.thoughts.append(f"{NAMES[a]:<6} score {score:6.1f}   {note}")

        self.steps += 1
        if choices:
            action = max(choices)[1]
            target = add(here, ACTIONS[action])
            bumped = self.world.occupied(target)
            if not bumped:
                self.world.robot = target
            self.last = action
            self.thoughts.append(f"Decision: go {NAMES[action]}")
        else:
            action, bumped = None, False
            self.waits += 1
            self.thoughts.append("Decision: WAIT, no move is safe")
        struck = self.world.move_obstacles(here)

        if bumped or struck:
            self.hits += 1
            if action is not None:
                self.bad[(here, action)] = self.bad.get((here, action), 0) + 1
                self.belief[add(here, ACTIONS[action])] = 0.99
                if self.on[3]:
                    self.counterfactual(state, here, action)
        self.visits[self.world.robot] = self.visits.get(self.world.robot, 0) + 1
        self.path.append(self.world.robot)
        self.success = self.world.robot == GOAL
        self.done = self.success or self.steps >= MAX_STEPS

    # 5. Counterfactual learning: "what if I had moved another way?"
    def counterfactual(self, state, here, failed):
        values = self.brain.q.setdefault(state, [0.0] * 4)
        values[failed] += ALPHA * (-10 - values[failed])
        before = abs(GOAL[0] - here[0]) + abs(GOAL[1] - here[1])
        for a, d in enumerate(ACTIONS):
            if a == failed:
                continue
            c = add(here, d)             # imagined using the robot's own map
            if self.belief.get(c, 1.0) > 0.5:
                reward = -10
            else:
                reward = 1 if abs(GOAL[0] - c[0]) + abs(GOAL[1] - c[1]) < before else -2
            values[a] += ALPHA * 0.5 * (reward + GAMMA * max(values) * (reward > -10) - values[a])


# ---------- Experiment: what does each module add? ----------
def run(trained, on, seed, trap):
    brain = Brain(seed)
    brain.q = {k: v[:] for k, v in trained.q.items()}
    agent = Agent(brain, World(seed, trap), on)
    while not agent.done:
        agent.step()
    return agent


def experiment(trained, rooms=300):
    setups = [("No modules (basic RL)", [False] * 5), ("All modules (NeuroBot X)", [True] * 5)]
    setups += [(f"All except {n}", [j != i for j in range(5)]) for i, n in enumerate(MODULES)]
    for trap in (False, True):
        print(f"\n{'TRAP' if trap else 'NORMAL'} rooms, sensor noise {NOISE:.0%}, {rooms} tests each")
        print(f"{'Setup':<32}{'Success':>9}{'Hits/run':>10}{'Steps':>8}")
        for name, on in setups:
            results = [run(trained, on, 1000 + i, trap) for i in range(rooms)]
            wins = [r for r in results if r.success]
            print(f"{name:<32}{100 * len(wins) / rooms:>8.1f}%"
                  f"{sum(r.hits for r in results) / rooms:>10.2f}"
                  f"{sum(r.steps for r in wins) / max(len(wins), 1):>8.0f}", flush=True)


# ---------- Dashboard ----------
CELL = 40


def draw(screen, font, agent, seed, trap):
    world = agent.world
    screen.fill((18, 22, 33))
    centre = lambda c: (20 + c[0] * CELL + CELL // 2, 40 + c[1] * CELL + CELL // 2)
    screen.blit(font.render("NeuroBot X", True, (120, 180, 255)), (20, 12))
    for x in range(COLS):
        for y in range(ROWS):
            rect = pygame.Rect(20 + x * CELL, 40 + y * CELL, CELL, CELL)
            p = agent.belief.get((x, y))
            shade = (236, 239, 244)
            if p is not None and 0.3 < p < 0.7:
                shade = (250, 226, 150)                  # yellow = unsure
            pygame.draw.rect(screen, (60, 68, 85) if (x, y) in world.walls else shade, rect)
            pygame.draw.rect(screen, (205, 210, 220), rect, 1)
    pygame.draw.rect(screen, (46, 170, 100), (*[v - 14 for v in centre(GOAL)], 28, 28))
    if len(agent.path) > 1:
        pygame.draw.lines(screen, (40, 110, 230), False, [centre(c) for c in agent.path], 3)
    for c in agent.predicted:
        if inside(c):
            pygame.draw.circle(screen, (225, 80, 80), centre(c), 14, 2)   # prediction
    for pos, _ in world.movers:
        pygame.draw.circle(screen, (245, 130, 48), centre(pos), 13)
    pygame.draw.circle(screen, (40, 110, 230), centre(world.robot), 15)

    status = "REACHED GOAL" if agent.success else "OUT OF TIME" if agent.done else "navigating"
    lines = [f"Room {seed}{' (trap)' if trap else ''}: {status}",
             f"Steps {agent.steps}   Hits {agent.hits}",
             f"Extra looks {agent.looks}   Waits {agent.waits}", "",
             "THINKING"] + agent.thoughts + ["", "MODULES"]
    lines += [f"{i + 1}  {n}: {'ON' if agent.on[i] else 'off'}" for i, n in enumerate(MODULES)]
    lines += ["", "Yellow = unsure   Red ring = predicted", "SPACE  N room  T trap  E experiment"]
    for i, text in enumerate(lines):
        screen.blit(font.render(text, True, (245, 247, 250)), (COLS * CELL + 40, 40 + i * 24))


def main():
    print("Training...")
    trained = Brain()
    trained.train()
    if "--experiment" in sys.argv:
        experiment(trained)
        return
    pygame.init()
    screen = pygame.display.set_mode((COLS * CELL + 430, ROWS * CELL + 80))
    pygame.display.set_caption("NeuroBot X")
    font = pygame.font.Font(None, 24)
    seed, trap, paused, speed = 7, False, False, 4
    on = [True] * 5
    agent = Agent(trained, World(seed, trap), on)
    clock = pygame.time.Clock()
    wait, running = 0, True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_n, pygame.K_t):
                    seed += event.key == pygame.K_n
                    trap ^= event.key == pygame.K_t
                    agent = Agent(trained, World(seed, trap), on)
                elif pygame.K_1 <= event.key <= pygame.K_5:
                    i = event.key - pygame.K_1
                    on[i] = not on[i]
                    agent.on[i] = on[i]
                elif event.key == pygame.K_UP:
                    speed = min(20, speed + 2)
                elif event.key == pygame.K_DOWN:
                    speed = max(2, speed - 2)
                elif event.key == pygame.K_e:
                    experiment(trained)
        if not paused:
            agent.step()
            if agent.done:
                wait += 1
                if wait > speed * 2:
                    seed, wait = seed + 1, 0
                    agent = Agent(trained, World(seed, trap), on)
        draw(screen, font, agent, seed, trap)
        pygame.display.flip()
        clock.tick(speed)
    pygame.quit()


if __name__ == "__main__":
    main()
