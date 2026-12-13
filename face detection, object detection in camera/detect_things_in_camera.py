import cv2
import os

# Load COCO class labels
classFile = "coco_class_labels.txt"
with open(classFile) as f:
    labels = f.read().strip().split("\n")

# Load SSD MobileNet model
modelFile = os.path.join("../models", "ssd_mobilenet_v2_coco_2018_03_29", "frozen_inference_graph.pb")
configFile = os.path.join("../models", "ssd_mobilenet_v2_coco_2018_03_29.pbtxt")
net = cv2.dnn.readNetFromTensorflow(modelFile, configFile)

# Parameters
in_width = 300
in_height = 300
conf_threshold = 0.5

# Open camera
cap = cv2.VideoCapture(0)
winname = "Object Detection Camera"
cv2.namedWindow(winname, cv2.WINDOW_NORMAL)

while cv2.waitKey(1) != 27:  # ESC to quit
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (in_width, in_height), (0, 0, 0), swapRB=True, crop=False)
    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            class_id = int(detections[0, 0, i, 1])
            label = labels[class_id] if class_id < len(labels) else "Unknown"

            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    cv2.imshow(winname, frame)

cap.release()
cv2.destroyAllWindows()
