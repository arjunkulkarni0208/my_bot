#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from vision_msgs.msg import Detection2DArray


class ManFollowerNode(Node):
    def __init__(self):
        super().__init__('man_follower_node')

        # Parameters
        self.declare_parameter('target_class', 'person')
        self.declare_parameter('image_width', 640.0)
        self.declare_parameter('target_size_x', 170.0)   # Desired bbox width in pixels (~2m distance)
        self.declare_parameter('size_deadband', 10.0)    # Pixel tolerance on size_x before moving forward/back
        self.declare_parameter('center_deadband', 20.0)  # Pixel tolerance on center.position.x before turning
        self.declare_parameter('kp_angular', 0.003)      # Angular velocity proportional gain
        self.declare_parameter('kp_linear', 0.0025)     # Linear velocity proportional gain
        self.declare_parameter('max_linear_speed', 0.5)  # m/s
        self.declare_parameter('max_angular_speed', 1.0) # rad/s
        self.declare_parameter('lost_timeout', 0.5)      # Stop robot if no person detected for this many seconds

        self.target_class = self.get_parameter('target_class').value
        self.image_width = float(self.get_parameter('image_width').value)
        self.target_size_x = float(self.get_parameter('target_size_x').value)
        self.size_deadband = float(self.get_parameter('size_deadband').value)
        self.center_deadband = float(self.get_parameter('center_deadband').value)
        self.kp_angular = float(self.get_parameter('kp_angular').value)
        self.kp_linear = float(self.get_parameter('kp_linear').value)
        self.max_linear = float(self.get_parameter('max_linear_speed').value)
        self.max_angular = float(self.get_parameter('max_angular_speed').value)
        self.lost_timeout = float(self.get_parameter('lost_timeout').value)

        # Subscribe to /detections
        self.sub = self.create_subscription(
            Detection2DArray,
            'detections',
            self.detections_callback,
            10
        )

        # Publish velocity commands to /cmd_vel
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)

        self.last_detection_time = self.get_clock().now()
        self.person_visible = False

        # Watchdog timer to stop the robot if detections stop arriving
        self.watchdog_timer = self.create_timer(0.1, self.watchdog_callback)

        self.get_logger().info(
            f'Man Follower Node started! Tracking "{self.target_class}" '
            f'(target_size_x={self.target_size_x}px, image_center_x={self.image_width / 2.0}px)'
        )

    def detections_callback(self, msg: Detection2DArray):
        # Find all detections matching 'person'
        person_detections = []
        for det in msg.detections:
            for hyp in det.results:
                if hyp.hypothesis.class_id == self.target_class:
                    person_detections.append(det)
                    break

        cmd = Twist()

        if not person_detections:
            # No person in this frame -> stop immediately
            if self.person_visible:
                self.get_logger().info('Person lost from view. Stopping.')
                self.person_visible = False
            self.cmd_pub.publish(cmd)
            return

        # Pick the closest/largest person (largest bbox.size_x)
        target = max(person_detections, key=lambda d: d.bbox.size_x)
        self.last_detection_time = self.get_clock().now()
        self.person_visible = True

        pos_x = target.bbox.center.position.x
        size_x = target.bbox.size_x

        # 1. Angular control using bbox.center.position.x
        # Image x=0 is left, x=640 is right, center is 320.
        # If pos_x < 320 (person is to the left), error_x > 0 -> turn left (+angular.z)
        image_center_x = self.image_width / 2.0
        error_x = image_center_x - pos_x
        if abs(error_x) > self.center_deadband:
            angular_z = self.kp_angular * error_x
            cmd.angular.z = max(-self.max_angular, min(self.max_angular, angular_z))
        else:
            cmd.angular.z = 0.0

        # 2. Linear control using bbox.size_x
        # If size_x < target_size_x (person is too far), error_size > 0 -> drive forward (+linear.x)
        # If size_x > target_size_x (person is too close), error_size < 0 -> back up (-linear.x)
        error_size = self.target_size_x - size_x
        if abs(error_size) > self.size_deadband:
            linear_x = self.kp_linear * error_size
            cmd.linear.x = max(-self.max_linear, min(self.max_linear, linear_x))
        else:
            cmd.linear.x = 0.0

        self.cmd_pub.publish(cmd)

    def watchdog_callback(self):
        # Safety stop if /detections topic stops publishing
        if self.person_visible:
            elapsed = (self.get_clock().now() - self.last_detection_time).nanoseconds / 1e9
            if elapsed > self.lost_timeout:
                self.get_logger().warning('Detection stream timed out. Stopping robot.')
                self.person_visible = False
                self.cmd_pub.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    node = ManFollowerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Ensure robot stops on exit
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
