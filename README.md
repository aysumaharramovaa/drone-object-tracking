# Drone Object Detection & Tracking

A computer vision project focused on detecting, tracking, and analyzing objects in aerial drone footage using deep learning and motion estimation techniques.

The system combines **YOLOv8 object detection**, **ByteTrack multi-object tracking**, and **camera motion compensation** to improve object tracking in dynamic aerial environments. It is designed to explore the challenges of drone-based visual perception, particularly small-object detection, camera movement, and maintaining consistent object identities across video frames.

The project also includes model training, performance evaluation, video analysis, and ONNX-based edge deployment experiments.

## Key Features

### 1. Deep Learning-Based Object Detection
- YOLOv8s fine-tuned on the VisDrone dataset.
- Detection of objects in aerial imagery, including pedestrians, vehicles, and other road users.
- Increased inference image resolution to 960 pixels to improve small-object detection.
- Configurable confidence thresholds and maximum detection limits.

### 2. Multi-Object Tracking
- ByteTrack-based object tracking.
- Persistent object IDs across consecutive video frames.
- Custom tracker configuration for aerial footage.
- Configurable tracking parameters to improve object association in crowded scenes.
- Visual tracking trails to represent object movement over time.

### 3. Camera Motion Estimation & Compensation
Drone movement introduces camera motion that can make object tracking more challenging.

To address this, the project implements:
- Feature detection and optical flow using OpenCV.
- Lucas–Kanade optical flow for tracking visual features.
- RANSAC-based affine transformation and homography estimation.
- Camera translation, rotation, and scale estimation.
- Motion compensation and video stabilization.
- Motion-compensated frame differences to distinguish background movement from independently moving objects.

### 4. Tracking Analytics
The system collects tracking information and generates statistics, including:
- Total number of unique tracked objects.
- Active object count per frame.
- Track duration and average track length.
- Detection frequency.
- Object identity statistics exported to CSV.

### 5. Edge Deployment Experiments
The project explores model optimization and deployment beyond standard PyTorch inference.

- ONNX model export.
- FP32 inference benchmarking.
- FP16 and INT8 optimization experiments.
- CPU inference performance evaluation.
- Benchmarking using Intel Core Ultra 7 hardware.

## Model Performance

The YOLOv8s model was fine-tuned on the VisDrone dataset using Google Colab with GPU acceleration.

| Metric | Result |
|---|---:|
| Model | YOLOv8s |
| Dataset | VisDrone |
| Training image size | 960 px |
| mAP@50 | 0.435 |
| mAP@50–95 | 0.260 |
| Car mAP@50 | 0.822 |

These results represent the current model evaluation and provide a baseline for further improvements in aerial object detection.

## Technology Stack

- **Programming:** Python
- **Deep Learning:** PyTorch, Ultralytics YOLOv8
- **Computer Vision:** OpenCV, NumPy
- **Object Tracking:** ByteTrack
- **Motion Estimation:** Optical Flow, RANSAC, Affine Transformations, Homography
- **Model Deployment:** ONNX
- **Data & Evaluation:** VisDrone, CSV, Google Colab
- **Hardware Benchmarking:** Intel Core Ultra 7

## Project Structure

| File | Description |
|---|---|
| `drone_track.py` | Main object detection and tracking pipeline |
| `camera_motion.py` | Camera motion estimation, compensation, and stabilization |
| `bytetrack_drone.yaml` | Custom ByteTrack configuration |
| `train_visdrone_colab.ipynb` | YOLOv8 training workflow |
| `edge_export_benchmark_colab.ipynb` | ONNX export and benchmarking experiments |
| `benchmark_onnx.py` | ONNX inference benchmarking |
| `tracks_bytetrack.csv` | Exported object tracking statistics |
| `camera_motion.csv` | Camera motion measurements |

## Potential Applications

The techniques explored in this project can support research and development in:

- Autonomous drone perception.
- Aerial surveillance and traffic monitoring.
- Infrastructure inspection.
- Road-user detection and tracking.
- Search and rescue operations.
- Robotics and intelligent monitoring systems.

## Project Scope

This repository is an experimental computer vision and research project. It focuses on visual perception, object detection, multi-object tracking, camera motion analysis, and model optimization.

It does not implement autonomous flight control or drone navigation. Its primary purpose is to develop and evaluate the computer vision components that can contribute to more capable aerial robotic systems.

## Future Development

- Improving small-object detection accuracy.
- Evaluating tracking performance under camera motion and occlusion.
- Further tuning of ByteTrack parameters.
- Expanding ONNX optimization and edge inference benchmarks.
- Exploring real-time deployment on embedded computing platforms.

---

**Focus:** Computer Vision · Aerial Object Detection · Multi-Object Tracking · Motion Estimation · Drone Perception · Edge AI
