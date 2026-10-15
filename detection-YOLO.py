from ultralytics import YOLO
import cv2 as cv


cam = cv.VideoCapture(0)

model = YOLO("yolo-tune/tune/weights/best.pt")

while True:

    ret, frame = cam.read()

    results = model(frame, stream=False, conf=0.25)

    annotated_frame = results[0].plot()

    cv.imshow("YOLO Inference", annotated_frame)

    if not ret or cv.waitKey(1) == ord("q"):
        break








