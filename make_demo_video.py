"""Create videos/demo_shapes.mp4: coloured shapes moving and bouncing on a dark background."""
import os

import cv2
import numpy as np

W, H, FRAMES, FPS = 640, 480, 200, 25
rng = np.random.default_rng(3)


class Mover:
    def __init__(self, shape):
        self.shape = shape
        self.r = int(rng.integers(26, 38))
        self.pos = rng.uniform([60, 60], [W - 60, H - 60])
        ang = rng.uniform(0, 2 * np.pi)
        self.vel = 3.5 * np.array([np.cos(ang), np.sin(ang)])
        self.color = tuple(int(v) for v in rng.integers(150, 256, 3))
        self.angle = float(rng.integers(0, 90))

    def step(self):
        self.pos += self.vel
        for i, lim in enumerate([W, H]):
            if self.pos[i] < self.r + 5 or self.pos[i] > lim - self.r - 5:
                self.vel[i] *= -1
                self.pos += self.vel

    def draw(self, canvas):
        cx, cy = int(self.pos[0]), int(self.pos[1])
        if self.shape == "circle":
            cv2.circle(canvas, (cx, cy), self.r, self.color, -1)
            return
        pts = ([(-self.r, -self.r), (self.r, -self.r), (self.r, self.r), (-self.r, self.r)]
               if self.shape == "square" else [(0, -self.r), (self.r, self.r), (-self.r, self.r)])
        a = np.deg2rad(self.angle)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts = (np.array(pts) @ rot.T + [cx, cy]).astype(np.int32)
        cv2.fillPoly(canvas, [pts], self.color)


def main(path="videos/demo_shapes.mp4"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    movers = [Mover(s) for s in ["circle", "square", "triangle"]]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for _ in range(FRAMES):
        frame = np.full((H, W, 3), 25, np.uint8)
        for m in movers:
            m.step()
            m.draw(frame)
        writer.write(frame)
    writer.release()
    print("Saved", path)


if __name__ == "__main__":
    main()
