import cv2
import numpy as np

# Create a dummy frame (black image)
frame = np.zeros((480, 640, 3), dtype=np.uint8)

# Example sentence
sentence = "Hello World"

# Draw rectangle + sentence
h, w, _ = frame.shape
cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 0), -1)
text_to_display = str(sentence) if sentence is not None else ""
cv2.putText(frame, text_to_display, (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

# Show the frame
cv2.imshow("Test Overlay", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()