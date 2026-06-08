#!/usr/bin/env python3
"""
Streamlit Interface for Hailo RTSP Multi-Camera Detection
Web-based UI for managing and viewing multiple RTSP camera streams with AI detection
"""

import streamlit as st
import cv2
import numpy as np
import threading
import queue
import time
import os
from datetime import datetime
from rtsp_process import SharedHailoDevice, HailoRTSPDetector
import pandas as pd
from PIL import Image


# Page configuration
st.set_page_config(
    page_title="Multi-Camera Object Detection",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        max-width: 100%;
    }
    .camera-container {
        border: 2px solid #4CAF50;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .stats-box {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if 'camera_urls' not in st.session_state:
        st.session_state.camera_urls = []

    if 'detection_running' not in st.session_state:
        st.session_state.detection_running = False

    if 'shared_device' not in st.session_state:
        st.session_state.shared_device = None

    if 'detectors' not in st.session_state:
        st.session_state.detectors = []

    if 'threads' not in st.session_state:
        st.session_state.threads = []

    if 'frame_queues' not in st.session_state:
        st.session_state.frame_queues = []

    if 'detection_stats' not in st.session_state:
        st.session_state.detection_stats = {}

    if 'hef_path' not in st.session_state:
        st.session_state.hef_path = 'yolov8n.hef'

    if 'confidence_threshold' not in st.session_state:
        st.session_state.confidence_threshold = 0.5

    if 'img_ph' not in st.session_state:
        st.session_state.img_ph = []

    if 'stats_ph' not in st.session_state:
        st.session_state.stats_ph = []

    if 'running_event' not in st.session_state:
        st.session_state.running_event = None

    if 'show_logs' not in st.session_state:
        st.session_state.show_logs = False


def add_camera():
    """Add a new camera URL"""
    url = st.session_state.new_camera_url
    if url and url not in st.session_state.camera_urls:
        st.session_state.camera_urls.append(url)
        st.success(f"Added camera: {url}")
    elif url in st.session_state.camera_urls:
        st.warning(f"Camera already exists: {url}")


def remove_camera(url):
    """Remove a camera URL"""
    if url in st.session_state.camera_urls:
        st.session_state.camera_urls.remove(url)
        st.success(f"Removed camera: {url}")


def save_all_logs(file_format='csv'):
    """Save detection logs from all cameras to files"""
    if len(st.session_state.detectors) == 0:
        st.error("No active detectors to save logs from")
        return None

    # Create logs directory if it doesn't exist
    logs_dir = "detection_logs"
    os.makedirs(logs_dir, exist_ok=True)

    # Generate timestamp for filename
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    saved_files = []

    for i, detector in enumerate(st.session_state.detectors):
        camera_id = st.session_state.camera_urls[i].replace(" ", "_").replace("/", "_").replace(":", "_")

        if file_format == 'csv':
            filename = f"{logs_dir}/camera_{i+1}_{camera_id}_{timestamp}.csv"
            success = detector.save_logs_to_csv(filename)
        else:  # json
            filename = f"{logs_dir}/camera_{i+1}_{camera_id}_{timestamp}.json"
            success = detector.save_logs_to_json(filename)

        if success:
            saved_files.append(filename)

    return saved_files


def detector_thread_wrapper(detector, camera_id, running_event, detection_stats, shared_device):
    """Wrapper for detector run that captures frames for display"""
    try:
        input_vstream_name = detector.input_vstream_info.name
        output_vstream_name = detector.output_vstream_info.name

        fps_start_time = time.time()
        fps_frame_count = 0
        fps = 0

        while running_event.is_set():
            # Read frame
            ret, frame = detector.cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            # Preprocess
            input_data = detector.preprocess(frame)
            input_data = np.asarray(input_data, dtype=np.uint8)
            input_data = np.expand_dims(input_data, axis=0)

            # Inference using shared device
            output_data = shared_device.infer(
                input_data, input_vstream_name, output_vstream_name
            )

            # Postprocess
            detections = detector.postprocess(output_data, frame.shape[:2])

            # Update detection stats
            detected_objects = {}
            for (x1, y1, x2, y2, confidence, class_id) in detections:
                class_name = detector.class_names[class_id] if class_id < len(detector.class_names) else f"Class {class_id}"
                if class_name not in detected_objects:
                    detected_objects[class_name] = 0
                detected_objects[class_name] += 1

            # Log detections
            detector.maybe_log_detection(detected_objects)

            detection_stats[camera_id] = {
                'objects': detected_objects,
                'total_count': len(detections),
                'timestamp': time.time()
            }

            # Draw results
            frame = detector.draw_detections(frame, detections)

            # Calculate FPS
            fps_frame_count += 1
            if fps_frame_count >= 30:
                fps = fps_frame_count / (time.time() - fps_start_time)
                fps_start_time = time.time()
                fps_frame_count = 0

            # Draw info
            cv2.putText(frame, f"FPS: {fps:.1f} | Objects: {len(detections)}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Put frame in queue for display
            try:
                detector.q.put(frame, block=False)
            except queue.Full:
                try:
                    detector.q.get_nowait()  # Remove old frame
                    detector.q.put(frame, block=False)
                except:
                    pass

    except Exception as e:
        print(f"[ERROR] Camera {camera_id}: {e}")


def start_detection():
    """Start detection on all cameras"""
    if len(st.session_state.camera_urls) == 0:
        st.error("Please add at least one camera URL")
        return

    if st.session_state.detection_running:
        st.warning("Detection is already running")
        return

    try:
        # Create shared Hailo device
        st.info(f"Initializing Hailo device for {len(st.session_state.camera_urls)} cameras...")
        st.session_state.shared_device = SharedHailoDevice(st.session_state.hef_path)
        st.session_state.shared_device.start()

        # Create thread-safe running event
        st.session_state.running_event = threading.Event()
        st.session_state.running_event.set()  # Set to running

        # Create detectors
        st.session_state.detectors = []
        st.session_state.threads = []

        for i, url in enumerate(st.session_state.camera_urls):
            st.info(f"Connecting to camera {i+1}: {url}")
            detector = HailoRTSPDetector(
                shared_hailo_device=st.session_state.shared_device,
                rtsp_url=url,
                confidence_threshold=st.session_state.confidence_threshold
            )
            st.session_state.detectors.append(detector)

            # Start thread
            thread = threading.Thread(
                target=detector_thread_wrapper,
                args=(detector, i, st.session_state.running_event, st.session_state.detection_stats, st.session_state.shared_device),
                daemon=True
            )
            st.session_state.threads.append(thread)

        # Mark as running and start threads
        st.session_state.detection_running = True
        for thread in st.session_state.threads:
            thread.start()

        st.success(f"Detection started on {len(st.session_state.camera_urls)} cameras!")

    except Exception as e:
        st.error(f"Failed to start detection: {e}")
        stop_detection()


def stop_detection():
    """Stop detection on all cameras"""
    st.session_state.detection_running = False

    # Signal threads to stop
    if st.session_state.running_event:
        st.session_state.running_event.clear()

    # Wait for threads to finish
    for thread in st.session_state.threads:
        if thread.is_alive():
            thread.join(timeout=2.0)

    # Cleanup detectors
    for detector in st.session_state.detectors:
        try:
            detector.cleanup()
        except:
            pass

    # Stop shared device
    if st.session_state.shared_device:
        try:
            st.session_state.shared_device.stop()
        except:
            pass

    # Reset state
    st.session_state.shared_device = None
    st.session_state.detectors = []
    st.session_state.threads = []
    st.session_state.detection_stats = {}
    st.session_state.running_event = None

    st.success("Detection stopped")


def main():
    """Main Streamlit application"""
    initialize_session_state()

    # Title
    st.title("📹 Hailo Multi-Camera Object Detection")
    st.markdown("Real-time object detection from multiple RTSP camera streams using Hailo AI accelerator")

    # Sidebar - Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Model settings
        st.subheader("Model Settings")
        st.session_state.hef_path = st.text_input(
            "HEF Model Path",
            value=st.session_state.hef_path,
            disabled=st.session_state.detection_running
        )

        st.session_state.confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.confidence_threshold,
            step=0.05,
            disabled=st.session_state.detection_running
        )

        st.divider()

        # Camera management
        st.subheader("📷 Camera Management")

        # Add camera
        st.text_input(
            "RTSP URL",
            key="new_camera_url",
            placeholder="rtsp://username:password@ip:port/stream",
            disabled=st.session_state.detection_running
        )

        col1, col2 = st.columns(2)
        with col1:
            st.button(
                "➕ Add Camera",
                on_click=add_camera,
                disabled=st.session_state.detection_running,
                #use_container_width=True
                width="stretch"
            )

        # Quick add presets
        with st.expander("Quick Add Presets"):
            num_test_cams = st.number_input("Number of test cameras", min_value=1, max_value=20, value=4)
            if st.button("Add Test Cameras", disabled=st.session_state.detection_running):
                for i in range(1, num_test_cams + 1):
                    url = f"rtsp://camera{i}.example.com/stream"
                    if url not in st.session_state.camera_urls:
                        st.session_state.camera_urls.append(url)
                st.rerun()

        st.divider()

        # Camera list
        st.subheader(f"Active Cameras ({len(st.session_state.camera_urls)})")

        if len(st.session_state.camera_urls) == 0:
            st.info("No cameras added yet")
        else:
            for i, url in enumerate(st.session_state.camera_urls):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.text(f"{i+1}. {url[:40]}...")
                with col2:
                    if st.button("🗑️", key=f"remove_{i}", disabled=st.session_state.detection_running):
                        remove_camera(url)
                        st.rerun()

        st.divider()

        # Control buttons
        st.subheader("🎮 Controls")

        col1, col2 = st.columns(2)
        with col1:
            if st.button(
                "▶️ Start",
                disabled=st.session_state.detection_running or len(st.session_state.camera_urls) == 0,
                #use_container_width=True,
                width="stretch",
                type="primary"
            ):
                start_detection()
                st.rerun()

        with col2:
            if st.button(
                "⏹️ Stop",
                disabled=not st.session_state.detection_running,
                #use_container_width=True,
                width="stretch",
                type="secondary"
            ):
                stop_detection()
                st.rerun()

        # Status
        if st.session_state.detection_running:
            st.success("🟢 Detection Running")
        else:
            st.info("⚪ Detection Stopped")

        st.divider()

        # Detection History
        st.subheader("📊 Detection History")
        #if st.button("📋 View Detection Logs", use_container_width=True, disabled=len(st.session_state.detectors) == 0):
        if st.button("📋 View Detection Logs", width="stretch", disabled=len(st.session_state.detectors) == 0):
            st.session_state.show_logs = True

        # Save logs section
        st.subheader("💾 Save Logs")

        # File format selection
        save_format = st.radio(
            "File format:",
            ("CSV", "JSON"),
            horizontal=True,
            disabled=len(st.session_state.detectors) == 0
        )

        #if st.button("💾 Save All Logs", use_container_width=True, disabled=len(st.session_state.detectors) == 0, type="primary"):
        if st.button("💾 Save All Logs", width="stretch", disabled=len(st.session_state.detectors) == 0, type="primary"):
            with st.spinner("Saving logs..."):
                saved_files = save_all_logs(file_format=save_format.lower())
                if saved_files:
                    st.success(f"Successfully saved {len(saved_files)} log files!")
                    for file in saved_files:
                        st.text(f"✓ {file}")
                else:
                    st.warning("No logs to save or save failed")

    # Main content area
    if not st.session_state.detection_running:
        # Welcome screen
        st.info("👈 Configure cameras and click 'Start' to begin detection")

        # Instructions
        with st.expander("📖 How to Use", expanded=True):
            st.markdown("""
            ### Getting Started

            1. **Add Cameras**: Enter RTSP URLs in the sidebar and click "Add Camera"
            2. **Configure Model**: Set the path to your HEF model file
            3. **Adjust Threshold**: Set the confidence threshold for detections
            4. **Start Detection**: Click the "Start" button to begin processing all cameras

            ### RTSP URL Format
            ```
            rtsp://username:password@ip:port/stream
            ```

            ### Features
            - ✅ Unlimited cameras using shared Hailo device
            - ✅ Real-time object detection with YOLO models
            - ✅ Live video feeds with bounding boxes
            - ✅ Detection statistics per camera
            - ✅ FPS monitoring

            ### Requirements
            - Hailo 8 AI accelerator
            - HEF model file (e.g., yolov8m.hef)
            - Valid RTSP camera streams
            """)

    else:
        # Live detection display
        st.header("📡 Live Camera Feeds")

        # Statistics summary
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Active Cameras", len(st.session_state.camera_urls))
        with col2:
            total_detections = sum(
                stats.get('total_count', 0)
                for stats in st.session_state.detection_stats.values()
            )
            st.metric("Total Objects Detected", total_detections)
        with col3:
            st.metric("Model", st.session_state.hef_path.split('/')[-1])

        # Display camera feeds in grid
        num_cameras = len(st.session_state.detectors)
        cols_per_row = min(3, num_cameras)  # Max 3 columns

        # Create placeholder for camera feeds
        camera_containers = []
        st.session_state.img_ph = []
        st.session_state.stats_ph = []

        for i in range(0, num_cameras, cols_per_row):
            cols = st.columns(cols_per_row)
            for j in range(cols_per_row):
                if i + j < num_cameras:
                    camera_containers.append(cols[j])

        # Create image and stats placeholders for each camera
        for i, container in enumerate(camera_containers):
            with container:
                img_placeholder = st.empty()
                stats_placeholder = st.empty()
                st.session_state.img_ph.append(img_placeholder)
                st.session_state.stats_ph.append(stats_placeholder)

        # Display loop
        while st.session_state.detection_running:
            for i, detector in enumerate(st.session_state.detectors):
                try:
                    # Get frame from queue
                    frame = detector.q.get(timeout=0.1)

                    # Convert BGR to RGB for Streamlit
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # Update the placeholder
                    st.session_state.img_ph[i].image(
                        frame_rgb,
                        caption=f"Camera {i+1}: {st.session_state.camera_urls[i][:40]}...",
                        channels="RGB",
                        #use_container_width=True
                        width="stretch"
                    )

                    # Detection stats
                    stats = st.session_state.detection_stats.get(i, {})
                    objs = stats.get("objects", {})
                    if objs:
                        st.session_state.stats_ph[i].caption(
                            "Detected: " + ", ".join(f"{k}({v})" for k, v in objs.items())
                        )
                    

                except queue.Empty:
                    continue
                except Exception as e:
                    st.error(f"Camera {i+1} error: {e}")

            # Update every 100ms
            time.sleep(0.1)

            # Check if stop was requested
            if not st.session_state.detection_running:
                break

    # Detection Logs Display Section
    if st.session_state.show_logs and len(st.session_state.detectors) > 0:
        st.header("📋 Detection Logs")

        col1, col2 = st.columns([5, 1])
        with col2:
            if st.button("✖ Close"):
                st.session_state.show_logs = False
                st.rerun()

        # Display logs for each camera
        for i, detector in enumerate(st.session_state.detectors):
            with st.expander(f"📹 Camera {i+1} - {st.session_state.camera_urls[i][:50]}...", expanded=True):
                logs = detector.get_detection_logs()

                if len(logs) == 0:
                    st.info("No detections logged yet")
                else:
                    st.write(f"**Total detections logged:** {len(logs)}")

                    # Create a table view
                    # Convert logs to DataFrame
                    log_data = []
                    for log in reversed(logs[-50:]):  # Show last 50 logs in reverse order (newest first)
                        log_data.append({
                            "Time": log['display_time'],
                            "Objects Detected": log['summary']
                        })

                    if log_data:
                        df = pd.DataFrame(log_data)
                        #st.dataframe(df, use_container_width=True, hide_index=True)
                        st.dataframe(df, width="stretch", hide_index=True)

                    # Current detections
                    current = detector.get_current_detections()
                    if current:
                        st.write("**Current detections:**")
                        cols = st.columns(len(current))
                        for idx, (obj, count) in enumerate(current.items()):
                            cols[idx].metric(obj.capitalize(), count)


if __name__ == "__main__":
    main()
