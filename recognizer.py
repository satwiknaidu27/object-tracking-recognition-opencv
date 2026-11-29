"""Object recognition with HOG features + SVM classifier."""
import os

import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

IMG_SIZE = 64
_hog = cv2.HOGDescriptor((IMG_SIZE, IMG_SIZE), (16, 16), (8, 8), (8, 8), 9)


def extract_hog(image):
    """Convert a BGR/gray image into a HOG feature vector."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = cv2.GaussianBlur(image, (3, 3), 0)  # suppress pixel noise
    return _hog.compute(image).flatten()


def load_dataset(folder):
    """Expects folder/<class_name>/*.png|jpg"""
    X, y = [], []
    classes = sorted(d for d in os.listdir(folder)
                     if os.path.isdir(os.path.join(folder, d)))
    for label in classes:
        for name in os.listdir(os.path.join(folder, label)):
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            img = cv2.imread(os.path.join(folder, label, name))
            if img is None:
                continue
            X.append(extract_hog(img))
            y.append(label)
    return np.array(X), np.array(y), classes


def new_classifier():
    # SVM with probability calibration so we can show a confidence score
    return CalibratedClassifierCV(SVC(kernel="rbf", C=10, gamma="scale"), cv=3, ensemble=False)


class Recognizer:
    def __init__(self, model_path):
        self.model = joblib.load(model_path)

    def predict(self, crop):
        feat = extract_hog(crop).reshape(1, -1)
        probs = self.model.predict_proba(feat)[0]
        idx = int(np.argmax(probs))
        return self.model.classes_[idx], float(probs[idx])
