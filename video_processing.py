
import cv2

# Open uploaded video
cap = cv2.VideoCapture("test_video.mp4")

if not cap.isOpened():
    print("Cannot open video")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Car bounding box coordinates
    x1 = 650
    y1 = 580
    x2 = 725
    y2 = 645

    # Draw bounding box
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )

    # Add car label
    cv2.putText(
        frame,
        "Car",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display video
    cv2.imshow("Car Bounding Box", frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
