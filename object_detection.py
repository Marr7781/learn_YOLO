import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture(0)
#setting up only for camera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

model = YOLO('yolov8n.pt')

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("camera not working")
        break

    results = model.predict(frame)
    annotated_img = results[0].plot()

    cv2.imshow("object_detection", annotated_img)
    cv2.imshow("real_frame", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()