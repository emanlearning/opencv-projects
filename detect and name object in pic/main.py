import cv2
import os
import matplotlib.pyplot as plt
classId = "coco_class_labels.txt"

with open(classId) as f:
    labels = f.read().split("\n")

print(labels)

modelFile = os.path.join("../models", "ssd_mobilenet_v2_coco_2018_03_29", "frozen_inference_graph.pb")
configFile = os.path.join("../models", "ssd_mobilenet_v2_coco_2018_03_29.pbtxt")

net  = cv2.dnn.readNetFromTensorflow(modelFile, configFile)

# detect objects

def detect_objects(net, im, dim=300):

    blob = cv2.dnn.blobFromImage(im, 1.0, size=(dim, dim), mean=(0, 0, 0), swapRB=True, crop=False)
    net.setInput(blob)
    objects = net.forward()
    return objects

FONTFACE = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.7
THICKNESS = 1

# display text

def display_text(im, text, x, y):
    textsize = cv2.getTextSize(text, FONTFACE, FONT_SCALE, THICKNESS)
    dim = textsize[0]
    baseline = textsize[1]

    cv2.rectangle(im, (x, y - dim[1] - baseline), (x + dim[0], y + baseline), (0, 0, 0), cv2.FILLED)

    cv2.putText(im, text, (x, y - 5), FONTFACE, FONT_SCALE,
                (0, 255, 255), thickness=THICKNESS, lineType=cv2.LINE_AA)

# display objects

def display_objects(im, objects, threshold=0.25):
    rows, cols = im.shape[:2]

    for i in range(objects.shape[2]):
        classId = int(objects[0, 0, i, 1])  # class id
        score = float(objects[0, 0, i, 2])  # confidence score

        if score > threshold:
            x1 = int(objects[0, 0, i, 3] * cols)  # left
            y1 = int(objects[0, 0, i, 4] * rows)  # top
            x2 = int(objects[0, 0, i, 5] * cols)  # right
            y2 = int(objects[0, 0, i, 6] * rows)  # bottom

            display_text(im, labels[classId], x1, y1)
            cv2.rectangle(im, (x1, y1), (x2, y2), (255, 255, 255), 2)

    mp_img = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10, 7))
    plt.imshow(mp_img);plt.axis('off')
    plt.show()

im = cv2.imread(os.path.join("images", "street.jpg"))
objects = detect_objects(net, im)
display_objects(im, objects)