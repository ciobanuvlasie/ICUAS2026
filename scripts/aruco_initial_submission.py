#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseArray, PoseStamped, Point
from tf2_ros import Buffer, TransformListener

from ros2_aruco_interfaces.msg import ArucoMarkers
from icuas25_msgs.msg import TargetInfo

from crazyflie_interfaces.srv import GoTo
from builtin_interfaces.msg import Duration


def yaw_from_quaternion(qx: float, qy: float, qz: float, qw: float) -> float:
    """Return yaw (rad) from quaternion."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def duration_msg(t_sec: float) -> Duration:
    d = Duration()
    d.sec = int(t_sec)
    d.nanosec = int((t_sec - int(t_sec)) * 1e9)
    return d


class InitialSubmission(Node):
    def __init__(self):
        super().__init__('initial_submission')

        self.ns = '/cf_1'
        self.aruco_markers_topic = f'{self.ns}/aruco_markers'
        self.aruco_poses_topic   = f'{self.ns}/aruco_poses'
        self.pose_topic          = f'{self.ns}/pose'
        self.go_to_service       = f'{self.ns}/go_to'

        self.global_frame = 'world'

        # Detection state
        self.latest_markers = None
        self.latest_poses = None
        self.seen_ids = set()
        self.need_unique = 2

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Competition publisher
        self.pub_target = self.create_publisher(TargetInfo, '/target_found', 10)

        # go_to client (used only for scanning/rotation)
        self.go_to_cli = self.create_client(GoTo, self.go_to_service)
        self.go_to_cli.wait_for_service()

        # Current drone pose (needed to "rotate in place" with go_to)
        self.have_pose = False
        self.curr_x = 0.0
        self.curr_y = 0.0
        self.curr_z = 0.0
        self.curr_yaw_rad = 0.0

        # Search behavior (rotate in place)
        self.search_altitude = 1       # fixed altitude to avoid "up/down"
        self.climb_done = False          # climb once, then rotate
        self.scan_step_deg = 18.0
        self.scan_duration = 0.6
        self.send_interval = 0.65        # rate limit (sec)
        self.last_send_time = None

        # Timer / timeout
        self.t0 = self.get_clock().now()
        self.timer = self.create_timer(0.1, self.motion_tick)

        # Subs
        self.create_subscription(ArucoMarkers, self.aruco_markers_topic, self.on_markers, 10)
        self.create_subscription(PoseArray, self.aruco_poses_topic, self.on_poses, 10)
        self.create_subscription(PoseStamped, self.pose_topic, self.on_drone_pose, 10)

        self.get_logger().info('Nodul a pornit!!! ')

    def send_go_to(self, x: float, y: float, z: float, yaw_deg: float, t_sec: float, relative: bool = False):
        req = GoTo.Request()
        req.group_mask = 0
        req.relative = bool(relative)
        req.goal = Point(x=float(x), y=float(y), z=float(z))
        req.yaw = float(yaw_deg)  # degrees
        req.duration = duration_msg(t_sec)
        self.go_to_cli.call_async(req)

    def motion_tick(self):
        t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9

        # Stop scanning if we already detected enough unique tags or timeout
        if len(self.seen_ids) >= self.need_unique or t > 60.0:
            return

        if not self.have_pose:
            return

        # Rate-limit sending go_to
        now = self.get_clock().now()
        if self.last_send_time is not None:
            dt = (now - self.last_send_time).nanoseconds * 1e-9
            if dt < self.send_interval:
                return

        # Step 1: climb once to fixed altitude
        if not self.climb_done:
            yaw_deg = math.degrees(self.curr_yaw_rad)
            self.send_go_to(self.curr_x, self.curr_y, self.search_altitude, yaw_deg=yaw_deg, t_sec=2.0, relative=False)
            self.climb_done = True
            self.last_send_time = now
            return

        # Step 2: rotate in place (search)
        yaw_deg = math.degrees(self.curr_yaw_rad) + self.scan_step_deg
        self.send_go_to(self.curr_x, self.curr_y, self.search_altitude, yaw_deg=yaw_deg, t_sec=self.scan_duration, relative=False)
        self.last_send_time = now

    def on_drone_pose(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation

        self.curr_x = float(p.x)
        self.curr_y = float(p.y)
        self.curr_z = float(p.z)
        self.curr_yaw_rad = yaw_from_quaternion(float(q.x), float(q.y), float(q.z), float(q.w))
        self.have_pose = True

    def on_markers(self, msg: ArucoMarkers):
        self.latest_markers = msg
        self.try_publish()

    def on_poses(self, msg: PoseArray):
        self.latest_poses = msg
        self.try_publish()

    def try_publish(self):
        if self.latest_markers is None or self.latest_poses is None:
            return

        # HARD LIMIT: do not publish more than need_unique unique tags
        if len(self.seen_ids) >= self.need_unique:
            return

        ids = list(self.latest_markers.marker_ids)
        poses = list(self.latest_poses.poses)
        if len(ids) == 0 or len(poses) == 0 or len(ids) != len(poses):
            return

        source_frame = self.latest_markers.header.frame_id
        stamp = self.latest_markers.header.stamp

        for mid, pose in zip(ids, poses):
            if len(self.seen_ids) >= self.need_unique:
                break

            mid = int(mid)
            if mid in self.seen_ids:
                continue

            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = source_frame
            ps.pose = pose

            out_pose = ps
            try:
                out_pose = self.tf_buffer.transform(ps, self.global_frame)
            except Exception:
                pass

            out = TargetInfo()
            out.id = mid
            out.location.x = float(out_pose.pose.position.x)
            out.location.y = float(out_pose.pose.position.y)
            out.location.z = float(out_pose.pose.position.z)
            self.pub_target.publish(out)

            self.seen_ids.add(mid)
            self.get_logger().info(f'ID={mid}')

            


def main():
    rclpy.init()
    node = InitialSubmission()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
