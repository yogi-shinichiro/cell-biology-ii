"""Simple concave polygon selection in original video pixel coordinates."""
import math

import cv2
import numpy as np


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def edges_intersect(a, b, c, d):
    def on_segment(p, q, r):
        return cross(p, q, r) == 0 and min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])
    x1, x2, x3, x4 = cross(a,b,c), cross(a,b,d), cross(c,d,a), cross(c,d,b)
    return ((x1*x2 < 0 and x3*x4 < 0) or on_segment(a,b,c) or on_segment(a,b,d)
            or on_segment(c,d,a) or on_segment(c,d,b))


def validate_polygon(points, width, height):
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        raise ValueError("多角形の頂点を3点以上クリックしてください。")
    clean = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError("多角形の座標が不正です。")
        x, y = map(float, p)
        if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= width-1 or not 0 <= y <= height-1:
            raise ValueError("多角形の頂点を動画の内側に置いてください。")
        clean.append([round(x), round(y)])
    if len(clean) > 1 and clean[0] == clean[-1]:
        clean.pop()
    if len(clean) < 3 or len(set(map(tuple, clean))) != len(clean):
        raise ValueError("重複しない頂点を3点以上指定してください。")
    n = len(clean)
    for i in range(n):
        a, b, c = clean[i-1], clean[i], clean[(i+1)%n]
        if cross(a,b,c) == 0 and (b[0]-a[0])*(c[0]-b[0])+(b[1]-a[1])*(c[1]-b[1]) < 0:
            raise ValueError("辺を折り返して重ねないでください。")
        for j in range(i+1, n):
            if (i+1)%n == j or (j+1)%n == i:
                continue
            if edges_intersect(clean[i], clean[(i+1)%n], clean[j], clean[(j+1)%n]):
                raise ValueError("辺が交差しています。頂点を動かすか、1つ戻して修正してください。")
    area = abs(sum(clean[i][0]*clean[(i+1)%n][1]-clean[(i+1)%n][0]*clean[i][1] for i in range(n)))/2
    _, _, w, h = polygon_bounds(clean)
    if area < 2 or w < 3 or h < 3:
        raise ValueError("多角形の面積が小さすぎます。範囲を広げてください。")
    return clean


def polygon_bounds(points):
    xs, ys = zip(*points)
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    return int(left), int(top), int(right-left+1), int(bottom-top+1)


def polygon_mask(roi, points):
    x, y, w, h = roi
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [(np.array(points, dtype=np.int32)-[x,y]).astype(np.int32)], 255)
    return mask


def selection_boundary(mask):
    interior = cv2.erode(mask, np.ones((3,3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (mask > 0) & (interior == 0)


def boundary_clearance(mask, selected):
    padded = np.pad(mask, 1, mode='constant')
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    return float(max(0, distance[selected > 0].min()-1))
