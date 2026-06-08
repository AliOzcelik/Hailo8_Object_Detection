#!/usr/bin/env python3
"""
RTSP Object Detection with HailoRT
Real-time object detection from RTSP camera stream using Hailo AI accelerator
"""

import cv2
import numpy as np
import time
import json
import csv
from datetime import datetime
from hailo_platform import (HEF, VDevice, HailoStreamInterface, InferVStreams, InputVStreamParams,
                            OutputVStreamParams, FormatType)
import threading
import queue


# COCO class names (80 classes)
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


class SharedHailoDevice:
    """
    Shared Hailo device manager that allows multiple camera streams
    to use a single VDevice instance with thread-safe inference
    """
    def __init__(self, hef_path):
        """Initialize shared Hailo device"""
        print(f"[INFO] Initializing shared Hailo device with HEF: {hef_path}")

        # Load HEF
        self.hef = HEF(hef_path)

        # Get network group
        network_group_names = self.hef.get_network_group_names()
        self.network_group_name = network_group_names[0]
        print(f"[INFO] Network group: {self.network_group_name}")

        # Get input/output info
        input_vstreams_infos = self.hef.get_input_vstream_infos(self.network_group_name)
        output_vstreams_infos = self.hef.get_output_vstream_infos(self.network_group_name)

        self.input_vstream_info = input_vstreams_infos[0]
        self.output_vstream_info = output_vstreams_infos[0]

        # Get input shape
        self.input_height, self.input_width, self.input_channels = self.input_vstream_info.shape
        print(f"[INFO] Model input shape: {self.input_vstream_info.shape}")
        print(f"[INFO] Model output shape: {self.output_vstream_info.shape}")

        # Create single VDevice (shared across all cameras)
        self.target = VDevice()

        # Configure network group
        self.network_group = self.target.configure(self.hef)[0]

        # Create input/output virtual stream params
        self.input_vstreams_params = InputVStreamParams.make(self.network_group, quantized=False, format_type=FormatType.UINT8)
        self.output_vstreams_params = OutputVStreamParams.make(self.network_group, quantized=False, format_type=FormatType.FLOAT32)

        # Thread safety
        self.inference_lock = threading.Lock()
        self.active = False
        self.infer_pipeline = None
        self.network_group_activated = None

        print(f"[INFO] Shared Hailo device initialized successfully")

    def start(self):
        """Activate network group and create inference pipeline"""
        print("[INFO] Activating shared Hailo device...")
        self.network_group_activated = self.network_group.activate(self.network_group.create_params())
        self.network_group_activated.__enter__()

        self.infer_pipeline = InferVStreams(self.network_group, self.input_vstreams_params, self.output_vstreams_params)
        self.infer_pipeline.__enter__()

        self.active = True
        print("[INFO] Shared Hailo device activated")

    def stop(self):
        """Deactivate network group and cleanup"""
        if self.active:
            print("[INFO] Deactivating shared Hailo device...")
            if self.infer_pipeline:
                self.infer_pipeline.__exit__(None, None, None)
            if self.network_group_activated:
                self.network_group_activated.__exit__(None, None, None)
            self.active = False
            print("[INFO] Shared Hailo device deactivated")

    def infer(self, input_data, input_vstream_name, output_vstream_name):
        """Thread-safe inference"""
        if not self.active:
            raise RuntimeError("Hailo device is not active. Call start() first.")

        with self.inference_lock:
            input_dict = {input_vstream_name: input_data}
            output_dict = self.infer_pipeline.infer(input_dict)
            return output_dict[output_vstream_name]


class HailoRTSPDetector():
    def __init__(self, shared_hailo_device, rtsp_url, confidence_threshold=0.5):
        """Initialize Hailo RTSP Object Detector"""
        self.rtsp_url = rtsp_url
        self.confidence_threshold = confidence_threshold
        self.class_names = COCO_CLASSES

        # Use shared Hailo device
        self.shared_device = shared_hailo_device
        self.input_height = shared_hailo_device.input_height
        self.input_width = shared_hailo_device.input_width
        self.input_channels = shared_hailo_device.input_channels
        self.input_vstream_info = shared_hailo_device.input_vstream_info
        self.output_vstream_info = shared_hailo_device.output_vstream_info

        # Initialize RTSP
        self._initialize_rtsp()

        self.q = queue.Queue(maxsize=100)

        # Detection logging
        self.detection_logs = []  # List to store detection history
        self.current_detections = {}  # Current frame detections
        self.last_log_time = 0  # Last time a detection was logged
        self.log_interval = 2.0  # Log interval in seconds (log every 2 seconds)


    def _initialize_rtsp(self):
        """Initialize RTSP stream connection"""
        print(f"[INFO] Connecting to RTSP stream: {self.rtsp_url}")

        # Try different backends
        for i, backend in enumerate([cv2.CAP_FFMPEG, cv2.CAP_GSTREAMER, cv2.CAP_ANY]):
            self.cap = cv2.VideoCapture(self.rtsp_url, backend)
            if self.cap.isOpened():
                print(f"[INFO] Successfully connected using backend: {backend}")
                print(i)
                break

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open RTSP stream: {self.rtsp_url}")

        # Set buffer size to reduce latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Get stream properties
        self.stream_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.stream_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.stream_fps = self.cap.get(cv2.CAP_PROP_FPS)

        print(f"[INFO] Stream resolution: {self.stream_width}x{self.stream_height} @ {self.stream_fps} FPS")

    def preprocess(self, frame):
        """Preprocess frame for Hailo inference"""
        # Resize to model input size
        resized = cv2.resize(frame, (self.input_width, self.input_height))

        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        return rgb

    def postprocess(self, output, original_shape):
        """
        Postprocess Hailo NMS output
        Output format: List[List[np.ndarray]]
        - First list: batch (batch_size=1)
        - Second list: 80 classes
        - Each class contains detections as [y_min, x_min, y_maInferVStreamsx, x_max, confidence]
        """
        detections = []
        orig_h, orig_w = original_shape

        # Hailo NMS output: batch -> classes -> detections
        if isinstance(output, list) and len(output) > 0:
            # Get first batch
            batch_output = output[0]

            # Iterate through all 80 classes
            for class_id, class_detections in enumerate(batch_output):
                # Each class_detections is a list of detections for that class
                for det in class_detections:
                    if len(det) == 5:
                        # Format: [y_min, x_min, y_max, x_max, confidence]
                        y_min, x_min, y_max, x_max, confidence = det

                        if confidence > self.confidence_threshold:
                            # Convert normalized coordinates (0-1) to pixel coordinates
                            x1 = int(x_min * orig_w)
                            y1 = int(y_min * orig_h)
                            x2 = int(x_max * orig_w)
                            y2 = int(y_max * orig_h)

                            # Clip to boundaries
                            x1 = max(0, min(x1, orig_w))
                            y1 = max(0, min(y1, orig_h))
                            x2 = max(0, min(x2, orig_w))
                            y2 = max(0, min(y2, orig_h))

                            detections.append((x1, y1, x2, y2, float(confidence), class_id))

        return detections

    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame"""
        for (x1, y1, x2, y2, confidence, class_id) in detections:
            # Generate color based on class
            color = (
                int((class_id * 50) % 255),
                int((class_id * 100) % 255),
                int((class_id * 150) % 255)
            )

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Get class namedetections = self.postprocess(output_data, frame.shape[:2])
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"Class {class_id}"

            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            y_label = max(y1, label_size[1] + 10)

            cv2.rectangle(frame, (x1, y_label - label_size[1] - 10),
                         (x1 + label_size[0], y_label), color, -1)
            cv2.putText(frame, label, (x1, y_label - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        return frame

    def maybe_log_detection(self, detected_objects):
        """
        Log detections if enough time has passed since last log
        Args:
            detected_objects: Dictionary of detected objects {class_name: count}
        """
        current_time = time.time()

        # Update current detections
        self.current_detections = detected_objects.copy()

        # Check if we should log (based on interval)
        if current_time - self.last_log_time >= self.log_interval:
            if detected_objects:  # Only log if there are detections
                # Create summary string
                summary = ", ".join([f"{obj}: {count}" for obj, count in detected_objects.items()])

                # Create log entry
                log_entry = {
                    'timestamp': current_time,
                    'display_time': datetime.fromtimestamp(current_time).strftime('%Y-%m-%d %H:%M:%S'),
                    'detections': detected_objects.copy(),
                    'summary': summary
                }

                self.detection_logs.append(log_entry)
                self.last_log_time = current_time

    def get_detection_logs(self):
        """Return all detection logs"""
        return self.detection_logs

    def get_current_detections(self):
        """Return current detections"""
        return self.current_detections

    def save_logs_to_csv(self, filename):
        """
        Save detection logs to CSV file
        Args:
            filename: Path to save CSV file
        Returns:
            True if successful, False otherwise
        """
        try:
            if len(self.detection_logs) == 0:
                print(f"[WARNING] No logs to save for {filename}")
                return False

            with open(filename, 'w', newline='') as csvfile:
                fieldnames = ['timestamp', 'display_time', 'summary']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

                writer.writeheader()
                for log in self.detection_logs:
                    writer.writerow({
                        'timestamp': log['timestamp'],
                        'display_time': log['display_time'],
                        'summary': log['summary']
                    })

            print(f"[INFO] Saved {len(self.detection_logs)} logs to {filename}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to save logs to CSV: {e}")
            return False

    def save_logs_to_json(self, filename):
        """
        Save detection logs to JSON file
        Args:
            filename: Path to save JSON file
        Returns:
            True if successful, False otherwise
        """
        try:
            if len(self.detection_logs) == 0:
                print(f"[WARNING] No logs to save for {filename}")
                return False

            with open(filename, 'w') as jsonfile:
                json.dump(self.detection_logs, jsonfile, indent=2)

            print(f"[INFO] Saved {len(self.detection_logs)} logs to {filename}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to save logs to JSON: {e}")
            return False

    def run(self, display=True, save_output=None):
        """Run object detection on RTSP stream"""
        print("[INFO] Starting object detection...")
        print("[INFO] Press 'q' to quit, 's' to save screenshot")

        # Video writer
        video_writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(
                save_output, fourcc, 20.0,
                (self.stream_width, self.stream_height)
            )

        # FPS calculation
        fps_start_time = time.time()
        fps_frame_count = 0
        fps = 0

        try:
            # Get input/output vstream names
            input_vstream_name = self.input_vstream_info.name
            output_vstream_name = self.output_vstream_info.name

            print(f"[INFO] Input vstream: {input_vstream_name}")
            print(f"[INFO] Output vstream: {output_vstream_name}")

            while True:
                # Read frame
                ret, frame = self.cap.read()
                if not ret:
                    print("[WARNING] Failed to read frame, reconnecting...")
                    self._initialize_rtsp()
                    continue

                # Preprocess
                input_data = self.preprocess(frame)

                # Ensure input is numpy array with correct dtype
                input_data = np.asarray(input_data, dtype=np.uint8)

                # Add batch dimension for inference (batch_size=1)
                input_data = np.expand_dims(input_data, axis=0)

                # Inference using shared device (thread-safe)
                output_data = self.shared_device.infer(input_data, input_vstream_name, output_vstream_name)

                # Postprocess
                detections = self.postprocess(output_data, frame.shape[:2])

                # Log detections
                if len(detections) > 0:
                    detected_objects = {}
                    for (x1, y1, x2, y2, confidence, class_id) in detections:
                        class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"Class {class_id}"
                        if class_name not in detected_objects:
                            detected_objects[class_name] = 0
                        detected_objects[class_name] += 1
                    print(f"[DETECTION] {detected_objects}")

                # Draw results
                frame = self.draw_detections(frame, detections)

                # Calculate FPS
                fps_frame_count += 1
                if fps_frame_count >= 30:
                    fps = fps_frame_count / (time.time() - fps_start_time)
                    fps_start_time = time.time()
                    fps_frame_count = 0

                # Draw info
                cv2.putText(frame, f"FPS: {fps:.1f} | Objects: {len(detections)}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Save frame
                if video_writer:
                    video_writer.write(frame)

                # Display
                if display:
                    # Resize frame for smaller display window (50% of original size)
                    display_frame = cv2.resize(frame, (frame.shape[1]//2, frame.shape[0]//2))
                    # Put frame in queue for main thread to display
                    try:
                        self.q.put(display_frame, block=False)
                    except queue.Full:
                        # Skip frame if queue is full
                        pass

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        finally:
            self.cleanup(video_writer)

    def cleanup(self, video_writer=None):
        """Cleanup resources"""
        print("[INFO] Cleaning up...")

        if video_writer:
            video_writer.release()

        if self.cap:
            self.cap.release()

        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete")


