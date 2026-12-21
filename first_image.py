import cv2
import numpy as np

image = np.zeros((500, 500, 3), dtype=np.uint8)

cv2.rectangle(
    image,
    (100, 100),
    (400, 400),
    (0, 0, 255),
    3
)

cv2.putText(
    image,
    "My First Computer Vision Project",
    (30, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (255, 255, 255),
    2
)

cv2.imshow("Computer Vision", image)

cv2.waitKey(0)
cv2.destroyAllWindows()