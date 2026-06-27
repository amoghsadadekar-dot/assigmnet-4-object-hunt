import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np
import threading
import time
from ultralytics import YOLO


class YoloDetectorNode(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        self.model = YOLO("/home/ubuntu/yolov8s.pt")
        self.get_logger().info("YOLO model loaded")

        self.subscription = self.create_subscription(Image, 'camera/image', self.image_callback, 1)
        self.depth_subscription = self.create_subscription(Image, 'camera/depth_image', self.depth_callback, 1)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.bridge = CvBridge()
        self.latest_frame = None
        self.latest_depth = None
        self.frame_lock = threading.Lock()
        self.depth_lock = threading.Lock()
        self.running = True

        self.target = None
        self.state = "WAITING"

        self.target_linear = 0.0
        self.target_angular = 0.0
        self.create_timer(0.1, self.timer_cb)

        self.spin_thread = threading.Thread(target=self.spin_thread_func, daemon=True)
        self.spin_thread.start()

        self.prev_time = time.time()

        threading.Thread(target=self.get_target, daemon=True).start()

    def get_target(self):
        self.target = input("Enter target object (e.g. person, fire hydrant, bottle): ").strip().lower()
        print(f"Searching for: {self.target}")
        self.state = "SEARCHING"

    def spin_thread_func(self):
        while rclpy.ok() and self.running:
            rclpy.spin_once(self, timeout_sec=0.05)

    def timer_cb(self):
        msg = Twist()
        msg.linear.x = float(self.target_linear)
        msg.angular.z = float(self.target_angular)
        self.cmd_pub.publish(msg)

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self.frame_lock:
            self.latest_frame = frame

    def depth_callback(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        with self.depth_lock:
            self.latest_depth = depth

    def stop(self):
        self.running = False
        if self.spin_thread.is_alive():
            self.spin_thread.join(timeout=1)

    def publish_vel(self, linear=0.0, angular=0.0):
        self.target_linear = float(linear)
        self.target_angular = float(angular)

    def get_distance(self, cx, cy):
        with self.depth_lock:
            if self.latest_depth is None:
                return None
            depth = self.latest_depth.copy()
        try:
            h, w = depth.shape[:2]
            cx = max(1, min(cx, w - 2))
            cy = max(1, min(cy, h - 2))
            region = depth[cy-1:cy+2, cx-1:cx+2]
            valid = region[np.isfinite(region) & (region > 0)]
            if len(valid) == 0:
                return None
            return float(np.median(valid))
        except:
            return None

    def display_image(self):
        cv2.namedWindow("YOLO Detection", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow("YOLO Detection", 1600, 900)

        while rclpy.ok() and self.running:
            with self.frame_lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()

            if frame is not None:
                result = self.run_yolo(frame)
                cv2.imshow("YOLO Detection", result)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                self.publish_vel(0, 0)
                self.running = False
                break

        cv2.destroyAllWindows()

    def run_yolo(self, frame):
        CONF_THRESHOLD = 0.35
        results = self.model(frame, conf=CONF_THRESHOLD, imgsz=640, verbose=False)

        detections = []
        target_found = False
        status = self.state
        distance_str = "N/A"

        rows, cols = frame.shape[:2]

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = self.model.names[class_id]

                is_target = (self.target is not None and self.target in class_name.lower())
                color = (0, 255, 0) if is_target else self.class_color(class_id)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name} {confidence:.2f}"
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                text_y = max(y1 - 10, th + 10)
                cv2.rectangle(frame, (x1, text_y - th - baseline), (x1 + tw + 10, text_y + baseline), color, -1)
                cv2.putText(frame, label, (x1 + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                cv2.circle(frame, (cx, cy), 5, color, -1)

                if is_target and self.state not in ("WAITING", "DONE"):
                    target_found = True
                    dist = self.get_distance(cx, cy)

                    if dist is not None:
                        distance_str = f"{dist:.2f} m"
                        print(f"Distance to {self.target}: {dist:.2f} m")

                        if dist < 0.8:
                            self.state = "DONE"
                            self.publish_vel(0, 0)
                            print("Mission Completed! Target Reached Successfully.")
                        else:
                            self.state = "APPROACH"
                            err = cx - cols // 2
                            angular = -float(err) / (cols / 2) * 0.5
                            print(f"Publishing: linear=0.2, angular={angular}")
                            self.publish_vel(0.2, angular)
                    else:
                        err = cx - cols // 2
                        angular = -float(err) / (cols / 2) * 0.5
                        self.publish_vel(0.1, angular)

                detections.append(f"{class_name} ({confidence:.2f})")

        if not target_found and self.state == "SEARCHING":
            self.publish_vel(0.0, 0.3)
            print("Searching...")

        if not target_found and self.state == "APPROACH":
            self.state = "SEARCHING"

        current_time = time.time()
        fps = 1.0 / max(current_time - self.prev_time, 1e-6)
        self.prev_time = current_time

        dashboard_width = 350
        dashboard = np.zeros((frame.shape[0], dashboard_width, 3), dtype=np.uint8)
        cv2.putText(dashboard, "YOLO Hunt", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(dashboard, f"FPS: {fps:.1f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(dashboard, f"TARGET: {self.target or 'none'}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(dashboard, f"STATUS: {status}", (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(dashboard, f"DIST: {distance_str}", (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(dashboard, f"Objects: {len(detections)}", (20, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        y = 270
        for det in detections[:15]:
            cv2.putText(dashboard, det, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            y += 28

        return np.hstack((frame, dashboard))

    def class_color(self, class_id):
        np.random.seed(class_id)
        return tuple(int(c) for c in np.random.randint(100, 255, 3))


def main(args=None):
    print("OpenCV Version:", cv2.__version__)
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        node.display_image()
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_vel(0, 0)
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
