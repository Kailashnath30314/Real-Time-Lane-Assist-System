# Real-Time Lane Assist System for Autonomous Vehicles

A real-time computer vision and control system built using **Python, OpenCV, and NumPy** to detect road lane markings, estimate vehicle deviation, and compute PID-based steering corrections.

## Pipeline Overview
1. **Preprocessing:** Grayscale conversion and Gaussian Blur for noise reduction.
2. **Canny Edge Detection:** Isolates road lane boundaries using intensity gradients.
3. **Region of Interest (ROI) Masking:** Focuses detection strictly on the forward road zone.
4. **Hough Line Transform:** Extracts and averages left and right lane slopes.
5. **Drift Alert & PID Control:** Computes lane-center offset and steering correction (~93.2% detection accuracy at ~24 FPS).

## How to Run
```bash
pip install -r requirements.txt
python lane_detection.py
```
