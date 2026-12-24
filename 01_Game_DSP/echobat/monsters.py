"""Grid-based monster patrols, energy-dependent hearing and path following."""

from dataclasses import dataclass, field
from math import atan2, hypot, sqrt

import numpy as np

from .acoustics import first_wall
from .config import METRES_PER_CELL
from .maze import STEPS, routes, shortest_route


def cell(position):
    x, y = position
    return int(y/METRES_PER_CELL), int(x/METRES_PER_CELL)


def center(cell_index):
    y, x = cell_index
    return (x+.5)*METRES_PER_CELL, (y+.5)*METRES_PER_CELL


def grid_path(walls, start, goal):
    _, parent = routes(getattr(walls, "walls", walls), start)
    if goal not in parent:
        return []
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1]


def occluded(walls, origin, target):
    dx, dy = target[0]-origin[0], target[1]-origin[1]
    return hypot(dx, dy) > .02 and first_wall(walls, origin, atan2(dy, dx),
                                             hypot(dx, dy)-.01) is not None


def navigation_cell(maze, position):
    """Identify the reachable side of a partially occupied logical wall.

    Across a horizontal barrier the escape direction is vertical, and vice
    versa. Cast along that normal before choosing the adjacent open room.
    The nearest room by distance alone might be on the far side of a bend.
    """
    here = cell(position)
    walls = getattr(maze, "walls", maze)
    if not walls[here] or getattr(maze, "solid", None) is None:
        return here
    y, x = here
    px, py = position
    for dy, dx in STEPS:
        candidate = y+dy, x+dx
        if not (0 <= y+dy < len(walls) and 0 <= x+dx < walls.shape[1]) or walls[candidate]:
            continue
        cx, cy = center(candidate)
        exit_point = (cx if dx else px, cy if dy else py)
        if not occluded(maze, position, exit_point):
            return candidate
    return here


def path_from_position(maze, position, goal):
    """The first waypoint leads out of a wall recess before following BFS."""
    start = navigation_cell(maze, position)
    path = grid_path(maze, start, goal)
    if path and start != cell(position):
        return [cell(position), *path]
    return path


@dataclass
class Monster:
    position: tuple
    patrol: tuple
    patrol_trace: tuple = ()
    waypoint: int = 1
    state: str = "Patrol"
    path: list = field(default_factory=list)
    destination: tuple | None = None
    rest: float = 0
    move_timer: float = .2
    chase_timer: float = 0
    hearing_radius: float = 0
    stunned: float = 0.

    def route(self, walls, target):
        if target != self.destination or not self.path:
            self.path = [center(item) for item in grid_path(walls, cell(self.position), target)]
            if self.path and hypot(self.path[0][0]-self.position[0],
                                   self.path[0][1]-self.position[1]) < .02:
                self.path.pop(0)
            self.destination = target

    def hear(self, walls, position, rms, radius=None):
        self.hearing_radius = (min(4.8, .65 + 7.5*sqrt(max(0., rms)))
                               if radius is None else radius)
        distance = hypot(position[0]-self.position[0], position[1]-self.position[1])
        if occluded(walls, self.position, position):
            distance *= 1.7
        if distance <= self.hearing_radius:
            self.state, self.rest = "Investigate", .95
            self.route(walls, navigation_cell(walls, position))

    def update(self, walls, player, dt):
        self.move_timer = max(0., self.move_timer-dt)
        self.chase_timer = max(0., self.chase_timer-dt)
        distance = hypot(player[0]-self.position[0], player[1]-self.position[1])
        if distance < .72 and not occluded(walls, self.position, player):
            self.state, self.chase_timer = "Chase", 2.0
        if self.state == "Idle":
            self.rest -= dt
            if self.rest <= 0:
                self.state = "Patrol"
            return
        if self.state == "Chase":
            if not self.chase_timer:
                self.state = "Return"
            elif not self.move_timer:
                self.route(walls, navigation_cell(walls, player))
                self.move_timer = .23
        if self.state == "Patrol":
            self.route(walls, self.patrol[self.waypoint])
        if self.state == "Return":
            self.route(walls, self.patrol[0])
        speed = {"Chase": .94, "Investigate": .78, "Return": .65,
                 "Patrol": .57}.get(self.state, .57)
        if self.path:
            x, y = self.position
            tx, ty = self.path[0]
            remaining = hypot(tx-x, ty-y)
            step = speed*dt
            if remaining <= step:
                self.position = tx, ty
                self.path.pop(0)
            else:
                self.position = x+(tx-x)*step/remaining, y+(ty-y)*step/remaining
            return
        if self.state == "Investigate":
            self.rest -= dt
            if self.rest <= 0:
                self.state = "Return"
        elif self.state == "Return":
            self.state, self.waypoint = "Patrol", 1
        elif self.state == "Patrol":
            self.waypoint = (self.waypoint+1) % len(self.patrol)
            self.state, self.rest = "Idle", .38


def spawn(maze, count):
    start_distance, _ = routes(maze.walls, maze.start)
    route = set(shortest_route(maze))
    # Keep initial encounters away from spawn and away from the exit itself.
    candidates = [p for p, distance in start_distance.items()
                  if p[0] % 2 and p[1] % 2 and distance >= 13 and p not in route]
    monsters = []
    for _ in range(count):
        if not candidates:
            break
        photo = hasattr(maze, "regions") and maze.density.max() > 0
        point = max(candidates, key=lambda p: (min(start_distance[p],
                   min((abs(p[0]-cell(m.position)[0])+abs(p[1]-cell(m.position)[1])
                        for m in monsters), default=100)*3) +
                   (10*maze.density[p]/maze.density.max() if photo else 0), p))
        distance, _ = routes(maze.walls, point)
        turns = [p for p, steps in distance.items() if p[0] % 2 and p[1] % 2
                 and 3 <= steps <= 8 and start_distance[p] >= 10 and p != maze.exit]
        patrol = (point, *sorted(turns, key=lambda p: (-distance[p], p))[:2])
        if len(patrol) == 1:
            patrol += (next(p for p, steps in distance.items() if steps == 1),)
        trace = tuple(cell for i, before in enumerate(patrol)
                      for cell in grid_path(maze.walls, before, patrol[(i+1) % len(patrol)]))
        monsters.append(Monster(center(point), patrol, trace))
        candidates = [p for p in candidates if distance[p] > 7]
    return monsters
