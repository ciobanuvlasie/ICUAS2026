import math
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, Point

class DistanceMonitor(Node):
    def __init__(self):
        super().__init__('test_distanta')

        self.cf = None   # geometry_msgs/Point (from PoseStamped.pose.position)
        self.agv = None  # geometry_msgs/Point (direct)

        self.create_subscription(PoseStamped, '/cf_1/pose', self.cb_cf, 10)
        self.create_subscription(Point, '/AGV/pose', self.cb_agv, 10)

        self.create_timer(1.0, self.tick)  # print once per second

    def cb_cf(self, msg: PoseStamped):
        self.cf = msg.pose.position

    def cb_agv(self, msg: Point):
        self.agv = msg

    def tick(self):
        if self.cf is None or self.agv is None:
            self.get_logger().info("Asteapta pose de la drona si vehicul")
            return

        dx = self.cf.x - self.agv.x
        dy = self.cf.y - self.agv.y
        dz = self.cf.z - self.agv.z
        d = math.sqrt(dx*dx + dy*dy + dz*dz)

        self.get_logger().info(
            f"dist(cf_1, AGV) = {d:.3f} m | "
            f"cf=({self.cf.x:.2f},{self.cf.y:.2f},{self.cf.z:.2f}) "
            f"agv=({self.agv.x:.2f},{self.agv.y:.2f},{self.agv.z:.2f})"
        )

def main():
    rclpy.init()
    node = DistanceMonitor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
