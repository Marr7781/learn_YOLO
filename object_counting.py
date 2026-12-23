import cv2
from ultralytics import YOLO
import numpy as np

cap = cv2.VideoCapture("people.mp4")

model = YOLO("yolov8n.pt")
unique_ids = set()

TARGET_W = 480
TARGET_H = 360

while cap.isOpened():
    ret, frame = cap.read()
    frame = cv2.resize(frame, (TARGET_W, TARGET_H))
    if not ret:
        print("camera not working")
        break

    results = model.track(frame, classes=[0], persist=True, verbose=False)
    annotated_frame = results[0].plot()

    if results[0].boxes and results[0].boxes.id is not None:
        ids = results[0].boxes.id.numpy()
        for id in ids:
            unique_ids.add(id)

    cv2.putText(annotated_frame, f'count: {len(unique_ids)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("object_counting", annotated_frame)

    if cv2.waitKey(1) == 27:
        break


cap.release()
cv2.destroyAllWindows()