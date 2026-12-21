
import cv2
import time
import os
# Create folder automatically
os.makedirs("cropped_images", exist_ok=True)
VIDEO_PATH = "test_video.mp4"
TARGET_FPS = 10

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Cannot open video")
    exit()

original_fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Resolution:", width, "x", height)
print("Original FPS:", original_fps)

# Avoid requesting more unique frames than the source contains
output_fps = min(TARGET_FPS, original_fps)

# Save sampled video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    f"output_{TARGET_FPS}fps.mp4",
    fourcc,
    output_fps,
    (width, height)
)

frame_interval = original_fps / output_fps
frame_number = 0
saved_frames = 0

while True:

    start = time.perf_counter()

    ret, frame = cap.read()

    read_time = time.perf_counter() - start

    if not ret:
        break

    # Sample frames at the selected FPS
    if frame_number % max(1, round(frame_interval)) == 0:

        cv2.putText(
            frame,
            f"Target FPS: {TARGET_FPS}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Save cropped region
        crop = frame[100:400, 100:400]

        image_path = os.path.join(
    "cropped_images",
    f"crop_{saved_frames}.jpg"
    )

        cv2.imwrite(image_path, crop)

        out.write(frame)

        cv2.imshow("FPS Sampling", frame)

        saved_frames += 1

    frame_number += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    if frame_number == 1:
        print("First frame read time:", read_time, "seconds")

cap.release()
out.release()
cv2.destroyAllWindows()

print("Total frames read:", frame_number)
print("Total frames saved:", saved_frames)
print("Processing completed!")
