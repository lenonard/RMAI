"""Recognition of a horizontal gradient inside an axis-aligned concave astroid."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def prepare_astroid(rule):
    root = Path("templates").resolve()
    path = (root / rule["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Shape definition outside templates/")
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    shape, color = spec["shape"], spec["color"]
    if (shape["type"] != "superellipse_concave_4fold" or
            shape.get("rotation_deg", 0) != 0 or
            color["direction"] != "horizontal_left_to_right"):
        raise ValueError("Unsupported geometry or gradient direction")
    stops = sorted(color["stops"], key=lambda stop: stop["t"])
    ts = np.array([s["t"] for s in stops], np.float32)
    bgr = np.array([s["rgb"][::-1] for s in stops], np.float32)
    if len(ts) < 2 or ts[0] != 0 or ts[-1] != 1 or np.any(np.diff(ts) <= 0):
        raise ValueError("Gradient stops must increase from 0 to 1")
    if bgr.shape != (len(ts), 3) or not np.all((bgr >= 0) & (bgr <= 255)):
        raise ValueError("Invalid gradient color")
    power = float(shape["power_p"])
    lo, hi = spec.get("reproduction", {}).get("tunable_ranges", {}).get("power_p", [power, power])
    if not 2 <= lo <= power <= hi <= 8:
        raise ValueError("Invalid astroid power range")
    return {**rule, "powers": np.unique(np.r_[np.linspace(lo, hi, 7), power]),
            "stops": ts, "bgr": bgr}


def raster_shape(w, h, power):
    # Supersampling is important for sharp tips, particularly in small objects.
    factor = 4 if max(w, h) <= 256 else 2 if max(w, h) <= 1024 else 1
    theta = np.linspace(0, 2*np.pi, 720)
    x = np.sign(np.cos(theta)) * np.abs(np.cos(theta)) ** power
    y = np.sign(np.sin(theta)) * np.abs(np.sin(theta)) ** power
    coords = np.stack([(x+1)*(w*factor-1)/2, (y+1)*(h*factor-1)/2], axis=1)
    mask = np.zeros((h*factor, w*factor), np.uint8)
    cv.fillPoly(mask, [np.rint(coords).astype(np.int32)], 255)
    return cv.resize(mask, (w, h), interpolation=cv.INTER_AREA)


def gradient(w, rule):
    x = np.linspace(0, 1, w)
    return np.stack([np.interp(x, rule["stops"], channel)
                     for channel in rule["bgr"].T], axis=-1).astype(np.float32)


def candidate_colors(image, rule):
    # Admit pixels near any segment of the RGB gradient, regardless of position.
    pixels = image.astype(np.float32)
    best = np.full(image.shape[:2], np.inf, np.float32)
    for a, b in zip(rule["bgr"][:-1], rule["bgr"][1:]):
        d = b - a
        residual = pixels - a
        t = np.clip(np.sum(residual * d, axis=2) / max(float(d @ d), 1e-6), 0, 1)
        residual -= t[:, :, None] * d
        np.minimum(best, np.sum(residual * residual, axis=2), out=best)
    return (best <= rule.get("color_distance", 28)**2).astype(np.uint8)


def detect_astroid(image, rule, alpha=None):
    selected = candidate_colors(image, rule)
    if alpha is not None:
        selected[alpha < 128] = 0
    n, labels, stats, _ = cv.connectedComponentsWithStats(selected, connectivity=8)
    result = np.zeros(image.shape[:2], np.uint8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if min(w, h) < max(8, rule.get("min_size", 20) * .6) or area < 20:
            continue
        if abs(np.log(w / h)) > rule.get("max_aspect_error", .25):
            continue
        if not .12 <= area / (w*h) <= .60:
            continue
        best = None
        # Solid-color pixels underrepresent the narrow antialiased tips.
        # Search a slightly larger symmetric bounding box and compare the core.
        for fraction in (0, .06, .12, .18, .24):
            dx, dy = round(w*fraction), round(h*fraction)
            x0, y0 = max(0, x-dx), max(0, y-dy)
            x1, y1 = min(image.shape[1], x+w+dx), min(image.shape[0], y+h+dy)
            bw, bh = x1-x0, y1-y0
            if min(bw, bh) < rule.get("min_size", 20):
                continue
            hit = labels[y0:y1, x0:x1] == i
            patch = image[y0:y1, x0:x1].astype(np.float32)
            diff = patch - gradient(bw, rule)[None, :, :]
            for power in rule["powers"]:
                footprint = raster_shape(bw, bh, power)
                core = footprint >= 200
                iou = np.count_nonzero(core & hit) / max(1, np.count_nonzero(core | hit))
                if iou < rule.get("min_iou", .72):
                    continue
                overlap = core & hit
                rmse = np.sqrt(np.mean(diff[overlap]**2))
                if rmse > rule.get("max_color_rmse", 12):
                    continue
                score = iou - .01*rmse
                if best is None or score > best[0]:
                    best = (score, x0, y0, x1, y1, (footprint > 0) | hit)
        if best is not None:
            _, x0, y0, x1, y1, mask = best
            result[y0:y1, x0:x1] |= mask.astype(np.uint8) * 255
    return result
