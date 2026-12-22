# Computer Vision - Day 1: Foundations

## Overview
This repository contains my hands-on practice for Day 1 of learning Computer Vision using Python, OpenCV, and NumPy.

The focus is on understanding how images and videos are represented and processed programmatically.

## Technologies Used
- **Python** – Programming language
- **OpenCV** – Image and video processing
- **NumPy** – Numerical and image-array operations
- **VS Code** – Development environment
- **Git & GitHub** – Version control

## Topics Covered

### 1. Image Processing
- Understanding image dimensions and pixels
- Reading and displaying images
- Understanding RGB and BGR color formats
- Drawing rectangles, lines, and text
- Cropping and resizing images

### 2. Video Processing
- Reading video files using OpenCV
- Understanding FPS (Frames Per Second)
- Extracting individual frames
- Saving processed frames
- Creating output videos

### 3. FPS Sampling
- Sampling video at different frame rates
- Comparing 30 FPS, 10 FPS, and 5 FPS
- Understanding the effect of frame sampling on movement

### 4. Cropping and Saving
- Extracting specific regions from video frames
- Saving cropped images in a separate folder
- Organizing generated output files

## Project Structure

```text
ComputerVision-Day1/
├── first_image.py
├── video_processing.py
├── fps_sampling.py
├── README.md
├── .gitignore
└── cropped_images/
```

## Run the Scripts

From the repository root:

```powershell
python first_image.py
python video_processing.py
python fps_sampling.py
```

`test_video.mp4` and generated images/videos are intentionally ignored by Git.