import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture("people.mp4")

model = YOLO("yolov8n.pt")
TARGET_W = 480
TARGET_H = 360

while cap.isOpened():
    ret, frame = cap.read()
    frame = cv2.resize(frame, (TARGET_W, TARGET_H))

    if not ret:
        print("camera not working")
        break

    results = model.predict(frame, classes=[0]) #0 = people (only people)
    annotated_frame = results[0].plot()

    cv2.imshow("video_detection", annotated_frame)

    if cv2.waitKey(1) == 27:
        break


cap.release()
cv2.destroyAllWindows()