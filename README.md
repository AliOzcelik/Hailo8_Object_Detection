# Hailo8_Object_Detection
Multi camera object detection system run on Hailo 8 device.

A real-time multi-camera object detection system designed for the Hailo-8 AI accelerator. This project provides a web-based interface to monitor multiple RTSP streams simultaneously, perform high-speed inference using YOLO models, and analyze detection history.

## Overview

The system leverages the power of the Hailo-8 chip to handle multiple camera feeds in parallel. It includes two main interfaces: one for real-time monitoring and another for historical data analysis.

### Key Features
- **Parallel Processing**: Supports multiple RTSP streams using a thread-safe shared device manager.
- **Hardware Acceleration**: High-performance inference with YOLOv8/v11 models on Hailo-8.
- **Web UI**: User-friendly Streamlit dashboards for live viewing and configuration.
- **Automated Logging**: Saves detection events (person, car, etc.) to CSV and JSON formats.
- **Analytics**: Detailed statistics and trend charts for historical detection data.

## File Structure

- **`app.py`**: The primary dashboard for live monitoring. Add/remove cameras, configure model settings, and view real-time feeds with detection overlays.
- **`security_monitor.py`**: The analytics dashboard. Loads saved logs to provide insights, statistics, and activity charts.
- **`rtsp_process.py`**: The engine behind the system. Manages the Hailo device lifecycle, RTSP stream capture, and AI pre/post-processing.
- **`yolov11n.hef` / `yolov8n.hef`**: Compiled models optimized for the Hailo-8 NPU.
- **`camera.sh` / `logs.sh`**: Convenience scripts to launch the monitoring and analytics apps respectively.
- **`detection_logs/`**: Directory where the system stores detection history files.

## Data Flow

1. **Input**: Camera feeds are captured from RTSP URLs using OpenCV.
2. **Inference**: Frames are pre-processed and sent to the Hailo-8 chip. A shared device manager ensures multiple threads can safely use the hardware.
3. **Detection**: The system extracts bounding boxes and class labels (e.g., person, vehicle) from the model output.
4. **Display**: The web UI displays the live video with detection boxes and real-time FPS stats.
5. **Storage**: Significant detection events are logged to the `detection_logs` folder for later review.

## Setup & Usage

### 1. Requirements
Ensure you have the HailoRT drivers and software suite installed on your system.
```bash
pip install -r requirements.txt
```

### 2. Run the Monitor
To start the live camera monitoring system:
```bash
./camera.sh
```

### 3. Run the Log Viewer
To analyze detection history and statistics:
```bash
./logs.sh
```

## 📝 Configuration
- **Models**: You can swap between different `.hef` files in the sidebar settings.
- **Confidence**: Adjust the detection sensitivity on the fly via the UI.
- **Logs**: Choose between CSV or JSON formats for saving your detection data.
