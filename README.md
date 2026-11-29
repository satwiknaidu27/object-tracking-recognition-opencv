# Object Detection, Tracking & Recognition (OpenCV)

A classical computer-vision pipeline in Python that **detects** objects in a video, **tracks** them with persistent IDs, and **recognizes** what they are.

| Stage | Method |
|-------|--------|
| Detection (people) | HOG features + pre-trained linear SVM (OpenCV people detector) + non-max suppression |
| Detection (shapes demo) | Gaussian blur, Otsu threshold, contour extraction |
| Tracking | Centroid tracker (nearest-centroid matching, persistent IDs, motion trails) |
| Recognition | HOG features + SVM (RBF) classifier trained on your own image folders |

## Project structure
```
object-detection-tracking-recognition/
├── main.py               # run the full pipeline on a video / webcam
├── detector.py           # PeopleDetector (HOG+SVM) and ShapeDetector
├── tracker.py            # CentroidTracker
├── recognizer.py         # HOG feature extraction + SVM recognizer
├── train_recognizer.py   # train and evaluate the recognizer
├── make_demo_data.py     # creates a synthetic shapes dataset (no download needed)
├── make_demo_video.py    # creates a demo video of moving shapes
├── requirements.txt
├── data/  models/  outputs/  videos/
```

## Setup (VS Code)
```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Quick demo (works out of the box)
```bash
python make_demo_data.py         # dataset: circle / square / triangle
python make_demo_video.py        # videos/demo_shapes.mp4
python train_recognizer.py       # trains HOG + SVM, saves models/hog_svm.joblib
python main.py --mode shapes     # detect + track + recognize
```
Press **q** to close the window. The annotated video is saved to `outputs/result.mp4`.
Add `--no-display` to skip the preview window.

## People detection and tracking
Put any video with people in `videos/` (or use the webcam):
```bash
python main.py --mode people --source videos/people.mp4
python main.py --mode people --source 0
```

## Recognize your own objects
Create a folder of images, one sub-folder per class:
```
data/my_dataset/
├── cat/   *.jpg
├── dog/   *.jpg
└── car/   *.jpg
```
Train with `python train_recognizer.py --data data/my_dataset`. Recognition is applied on cropped detections, so your detector must produce boxes around those objects.

## Results
Run `python train_recognizer.py` and add your accuracy and `outputs/confusion_matrix.png` here. The demo shapes dataset is easy, so use a real dataset for meaningful numbers.

## Limitations
- HOG + SVM people detection is classical and can miss people or give false positives compared with deep-learning detectors such as YOLO.
- The centroid tracker can swap IDs when objects cross or overlap.
- The shape detector assumes a plain background; the recognizer only knows the classes it was trained on.

## Tech stack
Python, OpenCV, NumPy, scikit-learn, Matplotlib

## Author
Satwik Naidu Madaka · [GitHub](https://github.com/satwiknaidu27)
