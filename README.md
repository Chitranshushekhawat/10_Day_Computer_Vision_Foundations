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

## Day 2: CNN Classifier

### Part 1: Pretrained Classifier Baseline

Run a pretrained Ultralytics classifier on 20 local images:

```powershell
python day2_pretrained_classifier.py --source cropped_images --limit 20
```

The script writes `day2_predictions.csv`. Review the predictions and identify
cases where the model is confidently wrong.

### Part 2: Train a Two-Class Classifier

Prepare the airplane/automobile subset of CIFAR-10:

```powershell
python day2_prepare_cifar2.py
```

Train the classifier for 10 epochs:

```powershell
python day2_train_classifier.py --epochs 10 --device cpu
```

Plot training and validation accuracy:

```powershell
python day2_plot_accuracy.py
```

### Part 3: Domain-Shift Evaluation

Place 20 labeled images in a folder with one subfolder per class:

```text
day2_domain_test/
└── test/
    ├── airplane/
    └── automobile/
```

Evaluate the trained model:

```powershell
python day2_evaluate_classifier.py --source day2_domain_test/test --limit 20
```

Compare the accuracy with the CIFAR-10 test result. A lower score on the
different-source images indicates domain shift.

The 20 video-frame test is a proxy for a different camera source. The
folder name `automobile` supplies the true label for each frame.
