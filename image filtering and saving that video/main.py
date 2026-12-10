import cv2
import numpy as np
import sys

PREVIEW = 0
BLUR = 1
FEATURE = 2
CANNY = 3

features_pre = dict(maxCorners=500, qualityLevel=0.2, blockSize=9, minDistance=15)
s = 0
if len(sys.argv) > 1:
    s = sys.argv[1]

win_name = "camera_filter"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
image_filter = PREVIEW
alive = True
result = None

cap = cv2.VideoCapture(s)

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

out_avi = cv2.VideoWriter("yoooooo.avi", cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'), 51, (frame_width, frame_height))
out_mp4 = cv2.VideoWriter("yoooooo.mp4", cv2.VideoWriter_fourcc(*'XVID'), 51, (frame_width, frame_height))


while alive:
    has_frame, frame = cap.read()

    if not has_frame:
        break

    cv2.flip(frame, 1)

    if image_filter == PREVIEW:
        result = frame
    elif image_filter == BLUR:
        result = cv2.blur(frame, (13, 13))
    elif image_filter == CANNY:
        result = cv2.Canny(frame, 80, 150)
        # edges = cv2.Canny(frame, 100, 200)
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)  # convert 1 channel → 3 channels
    elif image_filter == FEATURE:
        result = frame
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = cv2.goodFeaturesToTrack(frame_gray, **features_pre)
        if corners is not None:
            for x, y in np.float32(corners).reshape(-1, 2):
                cv2.circle(result, (int(x), int(y)), 5, (0, 0, 255), 1)

    cv2.imshow(win_name, result)

    waitkey = cv2.waitKey(1)
    if waitkey == ord('q') or waitkey == ord('Q') or waitkey == 27:
        alive = False
    elif waitkey == ord('b') or waitkey == ord('B'):
        image_filter = BLUR
    elif waitkey == ord('p') or waitkey == ord('P'):
        image_filter = PREVIEW
    elif waitkey == ord('c') or waitkey == ord('C'):
        image_filter = CANNY
    elif waitkey == ord('f') or waitkey == ord('F'):
        image_filter = FEATURE

    out_avi.write(result)
    out_mp4.write(result)



cap.release()
out_avi.release()
out_mp4.release()
cv2.destroyAllWindows()

