#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
import cv2
import numpy as np


class WebcamPublisherNode(Node):
    def __init__(self):
        super().__init__('webcam_publisher_node')

        # Declare parameters
        self.declare_parameter('camera_id', 0)
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('frame_id', 'camera_link_optical')

        camera_id = self.get_parameter('camera_id').value
        fps = self.get_parameter('fps').value
        self.frame_id = self.get_parameter('frame_id').value

        # Publish on camera/image_raw matching object_detector.py
        self.publisher_ = self.create_publisher(
            Image,
            'camera/image_raw',
            qos_profile_sensor_data
        )

        # Open laptop webcam
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            self.get_logger().error(f'Failed to open camera with index {camera_id}')
        else:
            self.get_logger().info(
                f'Publishing webcam (index {camera_id}) to /camera/image_raw at {fps} FPS'
            )

        self.timer = self.create_timer(1.0 / fps, self.timer_callback)

    def timer_callback(self):
        if not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warning('Failed to capture frame from webcam')
            return

        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.height, msg.width = frame.shape[:2]
        msg.encoding = 'bgr8'
        msg.is_bigendian = 0
        msg.step = msg.width * 3
        msg.data = np.ascontiguousarray(frame).tobytes()
        self.publisher_.publish(msg)

    def destroy_node(self):
        if self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = WebcamPublisherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
