#!/usr/bin/env python3
import math
import heapq
import time

import rclpy
from rclpy.node import Node

from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import MarkerArray
from geometry_msgs.msg import Point

from crazyflie_interfaces.srv import GoTo


UNKNOWN = -1
FREE = 0
OCC_THRESH = 50  # >= 50 considerat ocupat (ajustabil)


def idx(x, y, w):
    return y * w + x


def world_to_grid(msg: OccupancyGrid, wx, wy):
    res = msg.info.resolution
    ox = msg.info.origin.position.x
    oy = msg.info.origin.position.y
    gx = int((wx - ox) / res)
    gy = int((wy - oy) / res)
    return gx, gy


def grid_to_world(msg: OccupancyGrid, gx, gy):
    res = msg.info.resolution
    ox = msg.info.origin.position.x
    oy = msg.info.origin.position.y
    wx = ox + (gx + 0.5) * res
    wy = oy + (gy + 0.5) * res
    return wx, wy


def neighbors4(x, y, w, h):
    for dx, dy in ((1,0), (-1,0), (0,1), (0,-1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            yield nx, ny


def is_free(grid: OccupancyGrid, x, y):
    v = grid.data[idx(x,y,grid.info.width)]
    return v == FREE


def is_occupied(grid: OccupancyGrid, x, y):
    v = grid.data[idx(x,y,grid.info.width)]
    return v >= OCC_THRESH


def a_star(grid: OccupancyGrid, start, goal):
    """
    A* pe grid. Folosim 4-neighbors ca sa fie stabil.
    Returneaza lista de celule [(x,y), ...] sau [] daca nu exista drum.
    """
    w, h = grid.info.width, grid.info.height
    sx, sy = start
    gx, gy = goal

    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        return []
    if is_occupied(grid, gx, gy) or is_occupied(grid, sx, sy):
        return []
    # conservator: nu planificam prin UNKNOWN; doar prin FREE
    if not is_free(grid, sx, sy) or not is_free(grid, gx, gy):
        return []

    def heur(a, b):
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    open_set = []
    heapq.heappush(open_set, (0 + heur(start, goal), 0, start))

    came_from = {}
    gscore = {start: 0}

    while open_set:
        _, g, cur = heapq.heappop(open_set)
        if cur == goal:
            # reconstruct
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path

        for nx, ny in neighbors4(cur[0], cur[1], w, h):
            if is_occupied(grid, nx, ny):
                continue
            if not is_free(grid, nx, ny):  # blocam UNKNOWN pentru siguranta
                continue

            ng = g + 1
            n = (nx, ny)
            if n not in gscore or ng < gscore[n]:
                gscore[n] = ng
                came_from[n] = cur
                f = ng + heur(n, goal)
                heapq.heappush(open_set, (f, ng, n))

    return []


def count_unknown_in_radius(grid_raw: OccupancyGrid, center_g, radius_m):
    """
    Gain simplu: cate celule UNKNOWN intr-un cerc de raza radius_m.
    De ce e bun: e rapid si stabil, suficient pentru competitie.
    """
    w, h = grid_raw.info.width, grid_raw.info.height
    res = grid_raw.info.resolution
    rad = int(radius_m / res)

    cx, cy = center_g
    total = 0
    r2 = rad * rad

    for dy in range(-rad, rad+1):
        for dx in range(-rad, rad+1):
            if dx*dx + dy*dy > r2:
                continue
            x = cx + dx
            y = cy + dy
            if 0 <= x < w and 0 <= y < h:
                v = grid_raw.data[idx(x,y,w)]
                if v == UNKNOWN:
                    total += 1
    return total


class ExplorationManager(Node):
    def __init__(self):
        super().__init__('exploration_manager')

        # Params
        self.declare_parameter('grid_raw_topic', '/grid_raw')
        self.declare_parameter('grid_inflated_topic', '/grid_inflated')
        self.declare_parameter('frontier_centroids_topic', '/frontier_centroids')
        self.declare_parameter('pose_topic', '/cf_1/pose')
        self.declare_parameter('goto_service', '/cf_1/go_to')

        self.declare_parameter('info_radius_m', 3.0)     # R pentru gain
        self.declare_parameter('lambda_cost', 0.5)       # lambda
        self.declare_parameter('replan_period_s', 1.0)   # replanning
        self.declare_parameter('step_cells', 8)          # receding horizon: cati pasi din path executam
        self.declare_parameter('z_hold', 1.0)
        self.declare_parameter('goto_duration_s', 1.0)   # durata miscarii pe fiecare pas

        # State
        self.grid_raw = None
        self.grid_inf = None
        self.pose = None
        self.frontier_goals_world = []  # [(wx, wy, size_hint), ...]

        # Subscribers
        self.sub_raw = self.create_subscription(
            OccupancyGrid,
            self.get_parameter('grid_raw_topic').value,
            self.on_grid_raw,
            10
        )
        self.sub_inf = self.create_subscription(
            OccupancyGrid,
            self.get_parameter('grid_inflated_topic').value,
            self.on_grid_inf,
            self.on_grid_inf, 10
        )

        # NOTE: in ROS2 create_subscription expects callback then qos; fix:
        # We'll define properly below (can't in-line duplicate). We'll just keep one.

    def on_grid_raw(self, msg):
        self.grid_raw = msg

    def on_grid_inf(self, msg):
        self.grid_inf = msg

    def on_pose(self, msg):
        self.pose = msg

    def on_frontiers(self, msg: MarkerArray):
        # frontier_detector publica centroiduri ca spheres in MarkerArray
        goals = []
        for m in msg.markers:
            # luam doar sferele din ns frontier_centroids (daca ai ns diferit, ignori filtrul)
            if m.type not in (m.SPHERE, m.SPHERE_LIST):
                continue
            # SPHERE: position; SPHERE_LIST: points
            if m.type == m.SPHERE:
                goals.append((m.pose.position.x, m.pose.position.y, 1))
            elif m.type == m.SPHERE_LIST:
                for p in m.points:
                    goals.append((p.x, p.y, 1))
        self.frontier_goals_world = goals

    def setup(self):
        # re-creare subscribers corect (am preferat sa separ ca sa fie clar)
        self.destroy_subscription(self.sub_raw)
        self.sub_raw = self.create_subscription(
            OccupancyGrid,
            self.get_parameter('grid_raw_topic').value,
            self.on_grid_raw,
            10
        )
        self.sub_inf = self.create_subscription(
            OccupancyGrid,
            self.get_parameter('grid_inflated_topic').value,
            self.on_grid_inf,
            10
        )
        self.sub_pose = self.create_subscription(
            PoseStamped,
            self.get_parameter('pose_topic').value,
            self.on_pose,
            10
        )
        self.sub_frontiers = self.create_subscription(
            MarkerArray,
            self.get_parameter('frontier_centroids_topic').value,
            self.on_frontiers,
            10
        )

        # GoTo client
        self.goto_client = self.create_client(GoTo, self.get_parameter('goto_service').value)

        self.timer = self.create_timer(self.get_parameter('replan_period_s').value, self.tick)
        self.get_logger().info("ExplorationManager ready.")

    def choose_best_goal(self):
        """
        Alege goal cu score = gain - lambda*cost
        cost: distanta pe grid (A* pana la goal) daca exista; altfel ignoram
        """
        if self.grid_raw is None or self.grid_inf is None or self.pose is None:
            return None

        if not self.frontier_goals_world:
            return None

        # Start in grid coords
        sx, sy = world_to_grid(self.grid_inf, self.pose.pose.position.x, self.pose.pose.position.y)

        best = None  # (score, goal_world, goal_grid, path)
        info_radius = float(self.get_parameter('info_radius_m').value)
        lam = float(self.get_parameter('lambda_cost').value)

        for (wx, wy, _) in self.frontier_goals_world:
            gx, gy = world_to_grid(self.grid_inf, wx, wy)

            # Goal trebuie sa fie FREE (conservator)
            w, h = self.grid_inf.info.width, self.grid_inf.info.height
            if not (0 <= gx < w and 0 <= gy < h):
                continue
            if not is_free(self.grid_inf, gx, gy):
                continue

            # Path cost cu A*
            path = a_star(self.grid_inf, (sx, sy), (gx, gy))
            if not path:
                continue
            cost = len(path) * self.grid_inf.info.resolution  # aprox in metri

            # Gain pe raw (unknown count in radius)
            gain = count_unknown_in_radius(self.grid_raw, (gx, gy), info_radius)

            score = gain - lam * cost
            if best is None or score > best[0]:
                best = (score, (wx, wy), (gx, gy), path)

        return best

    def send_goto(self, x, y, z, duration_s):
        req = GoTo.Request()
        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)
        req.duration = rclpy.duration.Duration(seconds=float(duration_s)).to_msg()
        req.yaw = 0.0  # optional: poti calcula yaw pe directia de mers
        return self.goto_client.call_async(req)

    def tick(self):
        if self.grid_raw is None or self.grid_inf is None or self.pose is None:
            return

        if not self.goto_client.service_is_ready():
            self.get_logger().warn("GoTo service not ready yet...")
            return

        chosen = self.choose_best_goal()
        if chosen is None:
            self.get_logger().warn("No valid frontier goal (yet).")
            return

        score, goal_world, goal_grid, path = chosen

        # Receding horizon: executam doar primii N pasi din path
        step_cells = int(self.get_parameter('step_cells').value)
        z_hold = float(self.get_parameter('z_hold').value)
        dur = float(self.get_parameter('goto_duration_s').value)

        # path[0] e start; luam path[min(step_cells, len-1)]
        k = min(step_cells, len(path)-1)
        next_cell = path[k]
        nx, ny = next_cell
        wx, wy = grid_to_world(self.grid_inf, nx, ny)

        self.get_logger().info(
            f"Chosen goal ({goal_world[0]:.2f},{goal_world[1]:.2f}) score={score:.1f} "
            f"-> next ({wx:.2f},{wy:.2f})"
        )

        self.send_goto(wx, wy, z_hold, dur)


def main():
    rclpy.init()
    node = ExplorationManager()
    node.setup()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
