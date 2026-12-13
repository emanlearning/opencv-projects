import cv2
import os
import sys

s = 0
if len(sys.argv)  > 1:
    s = int(sys.argv[1])

source = cv2.VideoCapture(s)

net = cv2.dnn.readNetFromCaffe("deploy.prototxt", "res10_300x300_ssd_iter_140000_fp16.caffemodel")

in_width = 300
in_height = 300
mean = [104, 117, 123]
conf_threshold = 0.7

winname = "camera preview"
cv2.namedWindow(winname, cv2.WINDOW_NORMAL)

while cv2.waitKey(1) != 27:
    has_frame, frame = source.read()
    if not has_frame:
        break
    frame = cv2.flip(frame, 1)
    frame_width = frame.shape[1]
    frame_height = frame.shape[0]

    blob = cv2.dnn.blobFromImage(frame, 1, (frame_width, frame_height),
                                 (0, 0, 0), swapRB=False, crop=False)
    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x_left_top = int(detections[0, 0, i, 3] * frame_width)
            y_left_top = int(detections[0, 0, i, 4] * frame_height)
            x_right_bottom = int(detections[0, 0, i, 5] * frame_width)
            y_right_bottom = int(detections[0, 0, i, 6] * frame_height)

            cv2.rectangle(frame, (x_left_top, y_left_top), (x_right_bottom, y_right_bottom), (0, 0, 0), 2)
            label = "Confidence: %.4f" % confidence
            label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            cv2.rectangle(frame, (x_left_top, y_left_top - label_size[1]),
                          (x_left_top + label_size[0], y_left_top - base_line),
                          (255, 255, 255), cv2.FILLED)
            cv2.putText(frame, label, (x_left_top, y_left_top),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0))

    t, _ = net.getPerfProfile()
    label = "Inference time: %.2f ms" % (t * 1000.0 / cv2.getTickFrequency())
    cv2.putText(frame, label, (0, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0))
    cv2.imshow(winname, frame)

source.release()
cv2.destroyAllWindows()