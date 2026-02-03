#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, Point
from crazyflie_interfaces.srv import GoTo


def norm2(x, y):
    return math.sqrt(x*x + y*y)


class Formatie3Drone(Node):
    def __init__(self):
        super().__init__('formatie_3drone')

        # Topics
        self.leader_pose_topic = '/cf_1/pose'
        self.f2_pose_topic = '/cf_2/pose'
        self.f3_pose_topic = '/cf_3/pose'

        # Services
        self.f2_goto_srv = '/cf_2/go_to'
        self.f3_goto_srv = '/cf_3/go_to'

        # ---- Formation params ----
        self.z_hold = 1.0

        # offsets in leader-heading frame (x=forward, y=left)
        # followers sit behind the leader: (-back, +/-side)
        self.back = 1.2     # meters behind leader
        self.side = 0.6     # lateral spacing

        # safety / smoothing
        self.d_min_pair = 0.8     # min distance between any two drones (basic anti-collision)
        self.r_max = 12.0         # recovery threshold to leader
        self.timer_hz = 5.0
        self.goto_duration = 0.4
        self.max_step = 1.0       # max movement per tick for each follower (m)

        # ---- State ----
        self.p1 = None
        self.p2 = None
        self.p3 = None

        self.p1_prev = None
        self.heading = 0.0  # radians, world frame

        # Subs
        self.create_subscription(PoseStamped, self.leader_pose_topic, self.cb_leader, 10)
        self.create_subscription(PoseStamped, self.f2_pose_topic, self.cb_f2, 10)
        self.create_subscription(PoseStamped, self.f3_pose_topic, self.cb_f3, 10)

        # Service clients
        self.cli2 = self.create_client(GoTo, self.f2_goto_srv)
        self.cli3 = self.create_client(GoTo, self.f3_goto_srv)

        self.get_logger().info(f'Waiting for {self.f2_goto_srv} and {self.f3_goto_srv} ...')
        self.cli2.wait_for_service()
        self.cli3.wait_for_service()
        self.get_logger().info('Services available.')

        # Timer loop
        self.create_timer(1.0 / self.timer_hz, self.on_timer)

    def cb_leader(self, msg: PoseStamped):
        p = msg.pose.position
        new_p1 = (p.x, p.y, p.z)

        # estimate heading from motion
        if self.p1 is not None:
            self.p1_prev = self.p1
            dx = new_p1[0] - self.p1_prev[0]
            dy = new_p1[1] - self.p1_prev[1]
            v = norm2(dx, dy)
            # update heading only if movement is meaningful
            if v > 0.02:
                self.heading = math.atan2(dy, dx)

        self.p1 = new_p1

    def cb_f2(self, msg: PoseStamped):
        p = msg.pose.position
        self.p2 = (p.x, p.y, p.z)

    def cb_f3(self, msg: PoseStamped):
        p = msg.pose.position
        self.p3 = (p.x, p.y, p.z)

    def on_timer(self):
        if self.p1 is None or self.p2 is None or self.p3 is None:
            return

        x1, y1, _ = self.p1
        x2, y2, _ = self.p2
        x3, y3, _ = self.p3

        # rotation from leader frame -> world
        ch = math.cos(self.heading)
        sh = math.sin(self.heading)

        # desired follower positions in leader frame
        # f2: behind-left, f3: behind-right (V formation)
        f2_lx, f2_ly = (-self.back, +self.side)
        f3_lx, f3_ly = (-self.back, -self.side)

        # convert to world
        f2_tx = x1 + (f2_lx * ch - f2_ly * sh)
        f2_ty = y1 + (f2_lx * sh + f2_ly * ch)

        f3_tx = x1 + (f3_lx * ch - f3_ly * sh)
        f3_ty = y1 + (f3_lx * sh + f3_ly * ch)

        # recovery if too far from leader (brutal but safe)
        d2 = norm2(x2 - x1, y2 - y1)
        d3 = norm2(x3 - x1, y3 - y1)
        if d2 > self.r_max:
            f2_tx, f2_ty = x1, y1
        if d3 > self.r_max:
            f3_tx, f3_ty = x1, y1

        # basic anti-collision between followers (if too close, push them apart laterally)
        d23 = norm2(x2 - x3, y2 - y3)
        if d23 < self.d_min_pair and d23 > 1e-6:
            # push along the line connecting them
            ux = (x2 - x3) / d23
            uy = (y2 - y3) / d23
            push = 0.5 * (self.d_min_pair - d23)
            f2_tx += ux * push
            f2_ty += uy * push
            f3_tx -= ux * push
            f3_ty -= uy * push

        # limit max step per tick (micro-waypoints)
        f2_tx, f2_ty = self.limit_step(x2, y2, f2_tx, f2_ty, self.max_step)
        f3_tx, f3_ty = self.limit_step(x3, y3, f3_tx, f3_ty, self.max_step)

        # send go_to to both followers
        self.send_goto(self.cli2, f2_tx, f2_ty, self.z_hold)
        self.send_goto(self.cli3, f3_tx, f3_ty, self.z_hold)

    def limit_step(self, x, y, tx, ty, max_step):
        dx = tx - x
        dy = ty - y
        step = norm2(dx, dy)
        if step > max_step and step > 1e-9:
            s = max_step / step
            tx = x + dx * s
            ty = y + dy * s
        return tx, ty

    def send_goto(self, client, x, y, z, yaw_deg=0.0):
        req = GoTo.Request()
        req.group_mask = 0
        req.relative = False

        req.goal = Point()
        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)

        req.yaw = float(yaw_deg)

        sec = int(self.goto_duration)
        nsec = int((self.goto_duration - sec) * 1e9)
        req.duration.sec = sec
        req.duration.nanosec = nsec

        client.call_async(req)


def main():
    rclpy.init()
    node = Formatie3Drone()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
