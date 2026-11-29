"""Train the HOG + SVM recognizer.

    python train_recognizer.py                      # uses data/shapes
    python train_recognizer.py --data data/my_dataset
"""
import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from recognizer import load_dataset, new_classifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/shapes")
    ap.add_argument("--out", default="models/hog_svm.joblib")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(f"{args.data} not found. Run `python make_demo_data.py` first "
                         "or point --data to your own folder of class sub-folders.")

    X, y, classes = load_dataset(args.data)
    print(f"Loaded {len(X)} images, classes: {classes}, feature length: {X.shape[1]}")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    clf = new_classifier().fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    print(f"Test accuracy: {accuracy_score(y_te, pred):.4f}\n")
    print(classification_report(y_te, pred))

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(y_te, pred, cmap="Blues")
    plt.title("HOG + SVM confusion matrix")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    joblib.dump(clf, args.out)
    print("Model saved to", args.out)


if __name__ == "__main__":
    main()
