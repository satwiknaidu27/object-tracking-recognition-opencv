"""Object detectors.

PeopleDetector : HOG features + pre-trained linear SVM (OpenCV's built-in people detector)
ShapeDetector  : classical contour detector (threshold -> contours), used for the demo
"""
import cv2
import numpy as np


def non_max_suppression(boxes, overlap=0.5):
    """Remove heavily overlapping boxes. boxes: list of (x, y, w, h)."""
    if len(boxes) == 0:
        return []
    b = np.array([[x, y, x + w, y + h] for x, y, w, h in boxes], dtype=float)
    x1, y1, x2, y2 = b.T
    area = (x2 - x1) * (y2 - y1)
    order = np.argsort(y2)
    keep = []
    while len(order):
        i = order[-1]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[:-1]])
        yy1 = np.maximum(y1[i], y1[order[:-1]])
        xx2 = np.minimum(x2[i], x2[order[:-1]])
        yy2 = np.minimum(y2[i], y2[order[:-1]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        ratio = inter / area[order[:-1]]
        order = order[:-1][ratio <= overlap]
    return [tuple(int(v) for v in boxes[i]) for i in keep]


class PeopleDetector:
    def __init__(self, width=640):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.width = width

    def detect(self, frame):
        scale = self.width / frame.shape[1]
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        scale = small.shape[1] / frame.shape[1]
        rects, _ = self.hog.detectMultiScale(
            small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        boxes = [(int(x / scale), int(y / scale), int(w / scale), int(h / scale))
                 for x, y, w, h in rects]
        return non_max_suppression(boxes)


class ShapeDetector:
    def __init__(self, min_area=400):
        self.min_area = min_area

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            if cv2.contourArea(c) >= self.min_area:
                boxes.append(tuple(int(v) for v in cv2.boundingRect(c)))
        return boxes
