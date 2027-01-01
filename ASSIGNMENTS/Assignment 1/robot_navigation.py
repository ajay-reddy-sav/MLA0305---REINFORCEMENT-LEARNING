
import numpy as np
import matplotlib.pyplot as plt
import random

# ==========================================
# INTELLIGENT ROBOT NAVIGATION USING Q-LEARNING
# ==========================================

GRID_SIZE = 8

START = (0, 0)
GOAL = (7, 7)

# Static obstacles
OBSTACLES = [
    (1, 1), (1, 3), (2, 3),
    (3, 1), (3, 5), (4, 5),
    (5, 2), (6, 4)
]

# Restricted warehouse areas
RESTRICTED = [
    (2, 1), (4, 2), (5, 5)
]

# Moving obstacle follows this repeating route
DYNAMIC_PATH = [
    (3, 3), (3, 4), (4, 4), (4, 3)
]

ACTIONS = {
    0: (-1, 0),  # Up
    1: (1, 0),   # Down
    2: (0, -1),  # Left
    3: (0, 1)    # Right
}

# Q-table state: robot row, robot column,
# moving obstacle row, moving obstacle column
Q = np.zeros((8, 8, 8, 8, 4))

# Learning parameters
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.9
EPSILON = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

EPISODES = 5000
MAX_STEPS = 150


def valid_position(position):
    r, c = position

    return (
        0 <= r < GRID_SIZE
        and 0 <= c < GRID_SIZE
        and position not in OBSTACLES
        and position not in RESTRICTED
        and position != GOAL or position == GOAL
    )


def get_next_position(position, action):
    dr, dc = ACTIONS[action]
    return (position[0] + dr, position[1] + dc)


def get_reward(position, next_position, obstacle_position):

    if next_position == GOAL:
        return 100

    if next_position == obstacle_position:
        return -30

    if next_position in OBSTACLES:
        return -20

    if next_position in RESTRICTED:
        return -25

    if not (
        0 <= next_position[0] < GRID_SIZE
        and 0 <= next_position[1] < GRID_SIZE
    ):
        return -20

    if next_position == position:
        return -10

    return -1


def train_robot():

    global EPSILON

    print("Training the autonomous robot...")

    for episode in range(EPISODES):

        robot = START
        obstacle_index = 0

        for step in range(MAX_STEPS):

            dynamic_obstacle = DYNAMIC_PATH[obstacle_index]

            state = (
                robot[0], robot[1],
                dynamic_obstacle[0], dynamic_obstacle[1]
            )

            # Epsilon-greedy action selection
            if random.random() < EPSILON:
                action = random.randint(0, 3)
            else:
                action = np.argmax(Q[state])

            proposed_position = get_next_position(robot, action)

            next_obstacle_index = (
                obstacle_index + 1
            ) % len(DYNAMIC_PATH)

            next_obstacle = DYNAMIC_PATH[next_obstacle_index]

            reward = get_reward(
                robot,
                proposed_position,
                next_obstacle
            )

            if reward in (-20, -25, -30):
                next_robot = robot
            elif reward == 100 or reward == -1:
                next_robot = proposed_position
            else:
                next_robot = robot

            next_state = (
                next_robot[0], next_robot[1],
                next_obstacle[0], next_obstacle[1]
            )

            # Q-learning update
            old_value = Q[state + (action,)]

            if next_robot == GOAL:
                future_value = 0
            else:
                future_value = np.max(Q[next_state])

            Q[state + (action,)] = (
                old_value
                + LEARNING_RATE
                * (
                    reward
                    + DISCOUNT_FACTOR * future_value
                    - old_value
                )
            )

            robot = next_robot
            obstacle_index = next_obstacle_index

            if robot == GOAL:
                break

        EPSILON = max(
            EPSILON_MIN,
            EPSILON * EPSILON_DECAY
        )

    print("Training completed!")


def test_robot():

    robot = START
    obstacle_index = 0

    path = [robot]
    visited = set()

    print("\nRobot navigation started...")

    for step in range(MAX_STEPS):

        dynamic_obstacle = DYNAMIC_PATH[obstacle_index]

        state = (
            robot[0], robot[1],
            dynamic_obstacle[0], dynamic_obstacle[1]
        )

        action = np.argmax(Q[state])

        proposed_position = get_next_position(robot, action)

        next_obstacle_index = (
            obstacle_index + 1
        ) % len(DYNAMIC_PATH)

        next_obstacle = DYNAMIC_PATH[next_obstacle_index]

        reward = get_reward(
            robot,
            proposed_position,
            next_obstacle
        )

        if reward in (-20, -25, -30):
            next_robot = robot
        else:
            next_robot = proposed_position

        robot = next_robot
        obstacle_index = next_obstacle_index

        path.append(robot)

        if robot == GOAL:
            print("Destination reached successfully!")
            break

        if robot in visited and step > 10:
            # Prevent endless demonstration loops
            pass

        visited.add(robot)

    if robot != GOAL:
        print("Robot could not reach the destination.")
        print("Try increasing the number of training episodes.")

    return path, robot == GOAL


def display_grid(path, success):

    grid = np.zeros((GRID_SIZE, GRID_SIZE))

    for r, c in OBSTACLES:
        grid[r, c] = 1

    for r, c in RESTRICTED:
        grid[r, c] = 2

    for r, c in DYNAMIC_PATH:
        grid[r, c] = 3

    for r, c in path:
        if (r, c) not in (START, GOAL):
            if (r, c) not in OBSTACLES and (r, c) not in RESTRICTED:
                grid[r, c] = 4

    grid[START] = 5
    grid[GOAL] = 6

    from matplotlib.colors import ListedColormap

    colors = [
        "white",       # Empty space
        "black",       # Static obstacle
        "red",         # Restricted zone
        "orange",      # Dynamic obstacle route
        "lightblue",   # Robot path
        "green",       # Starting point
        "yellow"       # Destination
    ]

    cmap = ListedColormap(colors)

    plt.figure(figsize=(8, 8))
    plt.imshow(grid, cmap=cmap, vmin=0, vmax=6)

    plt.xticks(range(GRID_SIZE))
    plt.yticks(range(GRID_SIZE))
    plt.grid(True, color="gray")

    plt.title(
        "Autonomous Robot Navigation Using Q-Learning"
    )

    plt.xlabel("Warehouse Columns")
    plt.ylabel("Warehouse Rows")

    plt.text(
        START[1], START[0], "START",
        ha="center", va="center", fontsize=7
    )

    plt.text(
        GOAL[1], GOAL[0], "GOAL",
        ha="center", va="center", fontsize=7
    )

    plt.figtext(
        0.5, 0.02,
        "Green: Start | Yellow: Goal | Black: Obstacle | "
        "Red: Restricted | Orange: Dynamic obstacle route | "
        "Blue: Robot path",
        ha="center", fontsize=8
    )

    plt.tight_layout()
    plt.show()


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    train_robot()

    robot_path, success = test_robot()

    print("\nRobot Path:")
    print(robot_path)

    print("\nTotal movements:", len(robot_path) - 1)

    display_grid(robot_path, success)
