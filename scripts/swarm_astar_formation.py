#!/usr/bin/env python3
import math
import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node

from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import PoseStamped, Point
from crazyflie_interfaces.srv import GoTo


@dataclass
class Vec2:
    x: float
    y: float


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def dist2(a: Vec2, b: Vec2) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


class AStarGrid:
    def __init__(self, grid: OccupancyGrid, treat_unknown_as_free: bool = True):
        self.grid = grid
        self.w = int(grid.info.width)
        self.h = int(grid.info.height)
        self.res = float(grid.info.resolution)
        self.ox = float(grid.info.origin.position.x)
        self.oy = float(grid.info.origin.position.y)
        self.data = list(grid.data)
        self.treat_unknown_as_free = treat_unknown_as_free

    def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(math.floor((x - self.ox) / self.res))
        gy = int(math.floor((y - self.oy) / self.res))
        gx = clamp(gx, 0, self.w - 1)
        gy = clamp(gy, 0, self.h - 1)
        return gx, gy

    def cell_to_world_center(self, gx: int, gy: int) -> Vec2:
        x = self.ox + (gx + 0.5) * self.res
        y = self.oy + (gy + 0.5) * self.res
        return Vec2(x, y)

    def idx(self, gx: int, gy: int) -> int:
        return gy * self.w + gx

    def is_blocked(self, gx: int, gy: int) -> bool:
        v = self.data[self.idx(gx, gy)]
        if v == 100:
            return True
        if v < 0 and not self.treat_unknown_as_free:
            return True
        return False

    def astar(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        sx, sy = start
        gx, gy = goal

        if self.is_blocked(sx, sy):
            return None
        if self.is_blocked(gx, gy):
            # daca goal e in obstacol (din cauza inflatiei), incercam sa gasim cel mai apropiat free
            found = self.find_nearest_free(goal, max_r=10)
            if found is None:
                return None
            gx, gy = found

        # 8-neighbor
        neigh = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]

        def h(x, y):
            return math.hypot(x - gx, y - gy)

        openq = []
        heapq.heappush(openq, (h(sx, sy), 0.0, (sx, sy)))
        came = { (sx, sy): None }
        gscore = { (sx, sy): 0.0 }

        while openq:
            _, gcur, (cx, cy) = heapq.heappop(openq)
            if (cx, cy) == (gx, gy):
                return self.reconstruct(came, (gx, gy))

            if gcur > gscore.get((cx, cy), 1e18):
                continue

            for dx, dy, cost in neigh:
                nx, ny = cx + dx, cy + dy
                if nx < 0 or nx >= self.w or ny < 0 or ny >= self.h:
                    continue
                if self.is_blocked(nx, ny):
                    continue

                ng = gcur + cost
                if ng < gscore.get((nx, ny), 1e18):
                    gscore[(nx, ny)] = ng
                    came[(nx, ny)] = (cx, cy)
                    f = ng + h(nx, ny)
                    heapq.heappush(openq, (f, ng, (nx, ny)))

        return None

    def find_nearest_free(self, cell: Tuple[int,int], max_r: int = 10) -> Optional[Tuple[int,int]]:
        cx, cy = cell
        if not self.is_blocked(cx, cy):
            return (cx, cy)
        for r in range(1, max_r+1):
            for dy in range(-r, r+1):
                for dx in range(-r, r+1):
                    nx, ny = cx + dx, cy + dy
                    if nx < 0 or nx >= self.w or ny < 0 or ny >= self.h:
                        continue
                    if not self.is_blocked(nx, ny):
                        return (nx, ny)
        return None

    @staticmethod
    def reconstruct(came: Dict[Tuple[int,int], Optional[Tuple[int,int]]], end: Tuple[int,int]) -> List[Tuple[int,int]]:
        path = []
        cur = end
        while cur is not None:
            path.append(cur)
            cur = came.get(cur)
        path.reverse()
        return path

    def sparsify_path(self, path: List[Tuple[int,int]], step_cells: int = 3) -> List[Vec2]:
        # ia cate un punct la fiecare step_cells pentru waypoint-uri mai rare
        if not path:
            return []
        out = []
        for i in range(0, len(path), step_cells):
            gx, gy = path[i]
            out.append(self.cell_to_world_center(gx, gy))
        # asigura finalul
        if out and (out[-1].x, out[-1].y) != (self.cell_to_world_center(*path[-1]).x, self.cell_to_world_center(*path[-1]).y):
            out.append(self.cell_to_world_center(*path[-1]))
        return out


class SwarmAStarFormation(Node):
    def __init__(self):
        super().__init__('swarm_astar_formation')

        # === params ===
        self.declare_parameter('flight_z', 1.2)
        self.declare_parameter('neighbor_spacing', 1.8)     # m
        self.declare_parameter('zigzag_offset', 0.4)        # m
        self.declare_parameter('replan_period_s', 1.0)
        self.declare_parameter('waypoint_step_cells', 3)
        self.declare_parameter('treat_unknown_as_free', True)
        self.declare_parameter('go_to_duration_s', 1.0)

        # baza (daca ai coordonate reale, pune-le aici)
        self.base_xy = Vec2(0.0, 0.0)

        self.cf_ids = [1,2,3,4,5]
        self.cf_pose: Dict[int, Vec2] = {}
        self.agv_xy: Optional[Vec2] = None
        self.grid: Optional[OccupancyGrid] = None

        # waypoint queues per drona
        self.waypoints: Dict[int, List[Vec2]] = {i: [] for i in self.cf_ids}
        self.active_wp_idx: Dict[int, int] = {i: 0 for i in self.cf_ids}

        # subs
        self.create_subscription(Point, "/AGV/pose", self.on_agv_point, 10)
        for i in self.cf_ids:
            self.create_subscription(PoseStamped, f'/cf_{i}/pose', lambda msg, i=i: self.on_cf_pose(i, msg), 10)
        self.create_subscription(OccupancyGrid, '/projected_map', self.on_map, 1)

        # go_to clients
        self.go_to_cli: Dict[int, rclpy.client.Client] = {}
        for i in self.cf_ids:
            cli = self.create_client(GoTo, f'/cf_{i}/go_to')
            self.go_to_cli[i] = cli

        # timers
        self.replan_timer = self.create_timer(self.get_parameter('replan_period_s').value, self.replan_tick)
        self.cmd_timer = self.create_timer(0.3, self.command_tick)

        self.get_logger().info("SwarmAStarFormation started. Waiting for /projected_map, /AGV/pose, /cf_i/pose ...")

    def on_map(self, msg: OccupancyGrid):
        self.grid = msg

    def on_agv_point(self, msg: Point):
        self.agv_xy = Vec2(msg.x, msg.y)

    def on_cf_pose(self, cf_id: int, msg: PoseStamped):
        self.cf_pose[cf_id] = Vec2(msg.pose.position.x, msg.pose.position.y)

    def compute_chain_targets(self) -> Optional[Dict[int, Vec2]]:
        if self.agv_xy is None:
            return None

        flight_z = float(self.get_parameter('flight_z').value)
        spacing = float(self.get_parameter('neighbor_spacing').value)
        zig = float(self.get_parameter('zigzag_offset').value)

        A = self.base_xy
        B = self.agv_xy
        total = dist2(A, B)
        if total < 1e-3:
            # AGV aproape de baza
            total = 1e-3

        # directie unitara A->B
        dx = (B.x - A.x) / total
        dy = (B.y - A.y) / total
        # perpendicular
        px, py = -dy, dx

        # ordinea pe lant: cf5..cf1
        ordered = [5,4,3,2,1]
        targets: Dict[int, Vec2] = {}

        for k, cf_id in enumerate(ordered):
            d = min(spacing * k, total)
            tx = A.x + dx * d
            ty = A.y + dy * d

            # zig-zag doar pentru relee (nu pentru cf5, cf1)
            if cf_id in (4,3,2):
                sign = 1.0 if cf_id in (4,2) else -1.0
                tx += px * zig * sign
                ty += py * zig * sign

            targets[cf_id] = Vec2(tx, ty)

        return targets

    def replan_tick(self):
        if self.grid is None or self.agv_xy is None:
            return
        # avem nevoie de pose pt toate (minim)
        if any(i not in self.cf_pose for i in self.cf_ids):
            return

        targets = self.compute_chain_targets()
        if targets is None:
            return

        grid = AStarGrid(self.grid, treat_unknown_as_free=bool(self.get_parameter('treat_unknown_as_free').value))
        step_cells = int(self.get_parameter('waypoint_step_cells').value)

        for i in self.cf_ids:
            start_xy = self.cf_pose[i]
            goal_xy = targets[i]

            s = grid.world_to_cell(start_xy.x, start_xy.y)
            g = grid.world_to_cell(goal_xy.x, goal_xy.y)
            path = grid.astar(s, g)
            if path is None:
                # daca nu gasim path, golim waypointurile (ramane pe loc)
                self.waypoints[i] = []
                self.active_wp_idx[i] = 0
                continue

            wps = grid.sparsify_path(path, step_cells=step_cells)
            self.waypoints[i] = wps
            self.active_wp_idx[i] = 0

        self.get_logger().info("Replanned paths for all drones.")

    def send_go_to(self, cf_id: int, wp: Vec2):
        cli = self.go_to_cli[cf_id]
        if not cli.service_is_ready():
            return

        z = float(self.get_parameter('flight_z').value)
        dur = float(self.get_parameter('go_to_duration_s').value)

        req = GoTo.Request()
        req.group_mask = 0  # 0 = individual (safe default)
        req.relative = False
        req.goal = Point(x=float(wp.x), y=float(wp.y), z=float(z))
        req.yaw = 0.0
        req.duration.sec = int(dur)
        req.duration.nanosec = int((dur - int(dur)) * 1e9)

        cli.call_async(req)

    def command_tick(self):
        # trimite urmatorul waypoint pentru fiecare drona
        if self.grid is None:
            return
        if any(i not in self.cf_pose for i in self.cf_ids):
            return

        for i in self.cf_ids:
            wps = self.waypoints.get(i, [])
            if not wps:
                continue

            idx = self.active_wp_idx[i]
            if idx >= len(wps):
                continue

            cur = self.cf_pose[i]
            wp = wps[idx]

            # daca am ajuns aproape, trecem la urmatorul
            if dist2(cur, wp) < 0.25:
                self.active_wp_idx[i] = min(idx + 1, len(wps))
                continue

            self.send_go_to(i, wp)


def main():
    rclpy.init()
    node = SwarmAStarFormation()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
