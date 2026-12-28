"""WHISPER orientation cube, adapted from HELIX's chamfered view cube.

Same aircraft axes: front -X, right +Y, top +Z. Kept local so standalone
WHISPER does not require HELIX. Click a face/edge/corner to snap; right-click
for its opposite. Double-click/Home resets isometric; F fits the airframe.
"""
from itertools import product
import math
import tkinter as tk

import numpy as np


def orientation_targets():
    """Six faces, twelve beveled edges, eight corners of a chamfered cube."""
    vertices = set()
    for axis in range(3):
        for signs in product((-1, 1), repeat=3):
            vertices.add(tuple(sign * (1. if i == axis else .65) for i, sign in enumerate(signs)))
    names = (("Front", "Rear"), ("Left", "Right"), ("Bottom", "Top"))
    targets = []
    for normal in product((-1, 0, 1), repeat=3):
        if normal == (0, 0, 0):
            continue
        n = np.asarray(normal, dtype=float)
        maximum = max(np.dot(p, n) for p in vertices)
        points = np.asarray([p for p in vertices if abs(np.dot(p, n)-maximum) < 1e-8])
        center = points.mean(axis=0)
        u = points[0]-center
        u /= np.linalg.norm(u)
        v = np.cross(n/np.linalg.norm(n), u)
        points = sorted(points, key=lambda p: math.atan2(np.dot(p-center, v), np.dot(p-center, u)))
        label = " / ".join(names[i][int(sign > 0)] for i, sign in enumerate(normal) if sign)
        targets.append((label, normal, tuple(tuple(p) for p in points)))
    return tuple(sorted(targets, key=lambda t: (sum(x != 0 for x in t[1]), t[0])))


TARGETS = orientation_targets()


def camera_angles(normal):
    x, y, z = normal
    if not any(normal):
        raise ValueError("Orientation requires a nonzero direction")
    return math.degrees(math.atan2(z, math.hypot(x, y))), (math.degrees(math.atan2(y, x)) if x or y else -90.)


class ViewCube(tk.Canvas):
    def __init__(self, master, preview):
        super().__init__(master, width=128, height=108, highlightthickness=0,
                         background="#202328", cursor="hand2", takefocus=True)
        self.preview = preview
        self.hover = None
        self.bind("<Button-1>", self.select_face)
        self.bind("<Button-3>", lambda event: self.select_face(event, opposite=True))
        self.bind("<Double-Button-1>", self.reset_view)
        self.bind("<Home>", self.reset_view)
        self.bind("<KeyPress-f>", self.fit_view)
        self.bind("<KeyPress-F>", self.fit_view)
        self.bind("<Motion>", self.motion)
        self.bind("<Leave>", self.leave)

    def reset_view(self, _event=None):
        self.preview.view(22, -125)
        return "break"

    def fit_view(self, _event=None):
        self.preview.fit_view()
        return "break"

    def target_at(self, event):
        for item in reversed(self.find_overlapping(event.x, event.y, event.x, event.y)):
            for tag in self.gettags(item):
                if tag.startswith("target:"):
                    return tag[7:]
        return None

    def select_face(self, event, opposite=False):
        label = self.target_at(event)
        if label is None:
            return
        self.preview.canvas.get_tk_widget().focus_set()
        self.hover = None
        normal = next(t[1] for t in TARGETS if t[0] == label)
        if opposite:
            normal = tuple(-n for n in normal)
        self.preview.view(*camera_angles(normal))
        return "break"

    def motion(self, event):
        label = self.target_at(event)
        if label != self.hover:
            self.hover = label
            self.refresh()

    def leave(self, _event=None):
        self.hover = None
        self.refresh()

    def refresh(self, _event=None):
        self.delete("all")
        elevation, azimuth, roll = (math.radians(v) for v in
                                  (self.preview.axes.elev, self.preview.axes.azim, self.preview.axes.roll))
        view = (math.cos(elevation)*math.cos(azimuth), math.cos(elevation)*math.sin(azimuth), math.sin(elevation))
        right = (-math.sin(azimuth), math.cos(azimuth), 0)
        up = (-math.sin(elevation)*math.cos(azimuth), -math.sin(elevation)*math.sin(azimuth), math.cos(elevation))
        dot = lambda a, b: sum(x*y for x, y in zip(a, b))
        def project(point):
            x, y = dot(point, right), dot(point, up)
            return 64+32*(x*math.cos(roll)+y*math.sin(roll)), 53-32*(-x*math.sin(roll)+y*math.cos(roll))
        for label, normal, points in sorted(TARGETS, key=lambda target: dot(target[1], view)):
            if dot(normal, view) <= 1e-8:
                continue
            degree = sum(n != 0 for n in normal)
            tags = ("target:"+label,)
            if degree == 1:
                tags += ("face:"+label.lower(),)
            fill = {1: "#e2e9ef", 2: "#afc4d5", 3: "#7fa1bb"}[degree]
            self.create_polygon([v for point in points for v in project(point)],
                                fill="#57b7ff" if label == self.hover else fill,
                                outline="#526d83", width=1, tags=tags)
            if degree == 1:
                center = tuple(sum(p[i] for p in points)/len(points) for i in range(3))
                self.create_text(*project(center), text=label, fill="#233747",
                                 font=("TkDefaultFont", 8), tags=tags)


    def destroy(self):
        self.preview = None
        super().destroy()
