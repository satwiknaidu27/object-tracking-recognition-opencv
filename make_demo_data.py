"""Create a small synthetic dataset (circle / square / triangle) in data/shapes/<class>/.

Lets you run the whole project without downloading anything.
To use your own objects, put images in data/<your_dataset>/<class_name>/ instead.
"""
import os

import cv2
import numpy as np

SIZE = 64
N_PER_CLASS = 300
rng = np.random.default_rng(0)


def draw(shape, canvas, color, center, r, angle):
    cx, cy = center
    if shape == "circle":
        cv2.circle(canvas, center, r, color, -1)
        return
    if shape == "square":
        pts = [(-r, -r), (r, -r), (r, r), (-r, r)]
    else:  # triangle
        pts = [(0, -r), (r, r), (-r, r)]
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = (np.array(pts) @ rot.T + [cx, cy]).astype(np.int32)
    cv2.fillPoly(canvas, [pts], color)


def main(out="data/shapes"):
    for shape in ["circle", "square", "triangle"]:
        folder = os.path.join(out, shape)
        os.makedirs(folder, exist_ok=True)
        for i in range(N_PER_CLASS):
            bg = int(rng.integers(0, 40))
            canvas = np.full((SIZE, SIZE, 3), bg, np.uint8)
            color = tuple(int(v) for v in rng.integers(120, 256, 3))
            r = int(rng.integers(18, 26))
            angle = float(rng.integers(0, 90))
            draw(shape, canvas, color, (SIZE // 2, SIZE // 2), r, angle)
            if rng.random() < 0.5:  # half the images get noise, half stay clean
                noise = rng.normal(0, 6, canvas.shape)
                canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(folder, f"{shape}_{i:03d}.png"), canvas)
    print(f"Dataset created in {out}/ ({N_PER_CLASS} images per class)")


if __name__ == "__main__":
    main()
