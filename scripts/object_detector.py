#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
import cv2
import numpy as np
from ultralytics import YOLO


class ObjectRecognitionNode(Node):
    def __init__(self):
        super().__init__('object_recognition_node')

        # Declare parameters for flexibility
        self.declare_parameter('model_path', 'yolov8n.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('publish_debug_image', True)

        model_path = self.get_parameter('model_path').value
        self.conf_threshold = self.get_parameter('confidence_threshold').value
        self.publish_debug = self.get_parameter('publish_debug_image').value

        # Load the YOLO model
        self.get_logger().info(f'Loading model: {model_path}...')
        self.model = YOLO(model_path)

        # Subscribe to camera/image_raw using SensorData QoS (Best Effort)
        self.subscription = self.create_subscription(
            Image,
            'camera/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        # Publishers
        self.detections_pub = self.create_publisher(Detection2DArray, 'detections', 10)
        if self.publish_debug:
            self.debug_img_pub = self.create_publisher(Image, 'camera/image_annotated', 10)

        self.get_logger().info('Object Recognition Node initialized and waiting for images.')

    @staticmethod
    def imgmsg_to_cv2(msg: Image) -> np.ndarray:
        """Convert sensor_msgs/Image (rgb8, bgr8, rgba8, bgra8, mono8) to BGR OpenCV image."""
        if msg.encoding in ('bgr8', 'rgb8'):
            channels = 3
        elif msg.encoding in ('bgra8', 'rgba8'):
            channels = 4
        elif msg.encoding in ('mono8', '8UC1'):
            channels = 1
        else:
            raise ValueError(f'Unsupported image encoding: {msg.encoding}')

        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, channels)
        if msg.encoding == 'rgb8':
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif msg.encoding == 'rgba8':
            return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif msg.encoding == 'bgra8':
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif channels == 1:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img

    @staticmethod
    def cv2_to_imgmsg(cv_image: np.ndarray, header) -> Image:
        """Convert BGR OpenCV image to sensor_msgs/Image."""
        msg = Image()
        msg.header = header
        msg.height, msg.width = cv_image.shape[:2]
        msg.encoding = 'bgr8'
        msg.is_bigendian = 0
        msg.step = msg.width * 3
        msg.data = np.ascontiguousarray(cv_image).tobytes()
        return msg

    def image_callback(self, msg: Image):
        # 1. Convert ROS Image message to OpenCV BGR image
        try:
            cv_image = self.imgmsg_to_cv2(msg)
        except Exception as e:
            self.get_logger().error(f'Image conversion failed: {e}')
            return

        # 2. Run object detection inference
        results = self.model(cv_image, conf=self.conf_threshold, verbose=False)

        # 3. Prepare Detection2DArray message
        detection_array = Detection2DArray()
        detection_array.header = msg.header  # Preserve original timestamp and frame_id

        for result in results:
            for box in result.boxes:
                # Extract bounding box (center_x, center_y, width, height)
                x_center, y_center, width, height = box.xywh[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = self.model.names[cls_id]

                detection = Detection2D()
                detection.header = msg.header

                # Populate BoundingBox2D
                detection.bbox.center.position.x = x_center
                detection.bbox.center.position.y = y_center
                detection.bbox.size_x = width
                detection.bbox.size_y = height

                # Populate Class & Confidence
                hypothesis = ObjectHypothesisWithPose()
                hypothesis.hypothesis.class_id = class_name
                hypothesis.hypothesis.score = conf
                detection.results.append(hypothesis)

                detection_array.detections.append(detection)

        # 4. Publish structured detections
        self.detections_pub.publish(detection_array)

        # 5. Optionally publish annotated image for RViz2 / rqt_image_view
        if self.publish_debug and len(results) > 0:
            annotated_frame = results[0].plot()
            debug_msg = self.cv2_to_imgmsg(annotated_frame, msg.header)
            self.debug_img_pub.publish(debug_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectRecognitionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()