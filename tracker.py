"""Simple centroid tracker: gives every object a persistent ID across frames."""
from collections import OrderedDict

import numpy as np


class CentroidTracker:
    def __init__(self, max_disappeared=15, max_distance=80):
        self.next_id = 0
        self.objects = OrderedDict()      # id -> centroid (x, y)
        self.boxes = OrderedDict()        # id -> last box (x, y, w, h)
        self.disappeared = OrderedDict()  # id -> frames missing
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def _register(self, centroid, box):
        self.objects[self.next_id] = centroid
        self.boxes[self.next_id] = box
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def _deregister(self, obj_id):
        del self.objects[obj_id]
        del self.boxes[obj_id]
        del self.disappeared[obj_id]

    def update(self, boxes):
        """boxes: list of (x, y, w, h). Returns dict id -> (centroid, box)."""
        if len(boxes) == 0:
            for obj_id in list(self.disappeared):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)
            return self._visible()

        centroids = np.array([(x + w // 2, y + h // 2) for x, y, w, h in boxes])

        if len(self.objects) == 0:
            for c, b in zip(centroids, boxes):
                self._register(tuple(c), b)
            return self._visible()

        ids = list(self.objects.keys())
        old = np.array(list(self.objects.values()))
        # distance matrix between existing objects (rows) and new detections (cols)
        dist = np.linalg.norm(old[:, None, :] - centroids[None, :, :], axis=2)

        used_rows, used_cols = set(), set()
        # greedy matching: closest pairs first
        for flat in np.argsort(dist, axis=None):
            r, c = divmod(int(flat), dist.shape[1])
            if r in used_rows or c in used_cols or dist[r, c] > self.max_distance:
                continue
            obj_id = ids[r]
            self.objects[obj_id] = tuple(centroids[c])
            self.boxes[obj_id] = boxes[c]
            self.disappeared[obj_id] = 0
            used_rows.add(r)
            used_cols.add(c)

        for r in set(range(len(ids))) - used_rows:
            obj_id = ids[r]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self._deregister(obj_id)

        for c in set(range(len(boxes))) - used_cols:
            self._register(tuple(centroids[c]), boxes[c])

        return self._visible()

    def _visible(self):
        return {i: (self.objects[i], self.boxes[i])
                for i in self.objects if self.disappeared[i] == 0}
