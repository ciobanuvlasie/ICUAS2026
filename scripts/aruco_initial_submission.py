#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseArray, PoseStamped, Twist
from tf2_ros import Buffer, TransformListener

from ros2_aruco_interfaces.msg import ArucoMarkers
from icuas25_msgs.msg import TargetInfo


class InitialSubmission(Node):
    def __init__(self):
        super().__init__('initial_submission')

        self.ns = '/cf_1'
        self.aruco_markers_topic = f'{self.ns}/aruco_markers'
        self.aruco_poses_topic   = f'{self.ns}/aruco_poses'
        self.cmd_vel_topic       = f'{self.ns}/cmd_vel'
        self.global_frame = 'world'

        self.latest_markers = None
        self.latest_poses = None
        self.seen_ids = set()
        self.need_unique = 2

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.pub_target = self.create_publisher(TargetInfo, '/target_found', 10)
        self.pub_cmd    = self.create_publisher(Twist, self.cmd_vel_topic, 10)

        self.create_subscription(ArucoMarkers, self.aruco_markers_topic, self.on_markers, 10)
        self.create_subscription(PoseArray, self.aruco_poses_topic, self.on_poses, 10)

        self.t0 = self.get_clock().now()
        self.timer = self.create_timer(0.1, self.motion_tick)

        self.get_logger().info('Nodul a fost pornit!.')

    def motion_tick(self):
        t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        if len(self.seen_ids) >= self.need_unique or t > 60.0:
            self.pub_cmd.publish(Twist())
            return

        msg = Twist()
        msg.linear.x = 0.15
        msg.angular.z = 0.25
        self.pub_cmd.publish(msg)

    def on_markers(self, msg: ArucoMarkers):
        self.latest_markers = msg
        self.try_publish()

    def on_poses(self, msg: PoseArray):
        self.latest_poses = msg
        self.try_publish()

    def try_publish(self):
        if self.latest_markers is None or self.latest_poses is None:
            return

        ids = list(self.latest_markers.marker_ids)
        poses = list(self.latest_poses.poses)
        if len(ids) == 0 or len(poses) == 0 or len(ids) != len(poses):
            return

        source_frame = self.latest_markers.header.frame_id
        stamp = self.latest_markers.header.stamp

        for mid, pose in zip(ids, poses):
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
            self.get_logger().info(f'Published target_found id={mid}, unique={len(self.seen_ids)}/{self.need_unique}')

            if len(self.seen_ids) >= self.need_unique:
                self.pub_cmd.publish(Twist())
                self.get_logger().info('Got 2 unique tags. Done.')
                return


def main():
    rclpy.init()
    node = InitialSubmission()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
