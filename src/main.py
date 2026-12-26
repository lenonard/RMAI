"""Run from project root. Use --preview to export masks without inpainting."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .gradient_shape import prepare_astroid, detect_astroid
else:
    from gradient_shape import prepare_astroid, detect_astroid


def read(path):
    image = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit image: {path}")
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    return image


def prepare(rule):
    r = rule.copy()
    kind = r["type"]
    if kind == "gradient_astroid":
        return prepare_astroid(r)
    if kind in ("color", "contour"):
        for key in ("low", "high"):
            if len(r[key]) != 3 or not all(0 <= v <= m for v, m in zip(r[key], (179, 255, 255))):
                raise ValueError("Expected HSV bounds in OpenCV units")
        return r
    if kind not in ("template", "orb"):
        raise ValueError(f"Unknown type: {kind}")
    root = Path("templates").resolve()
    path = (root / r["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Template outside templates/")
    sample = read(path)
    gray = cv.cvtColor(sample, cv.COLOR_BGR2GRAY)
    footprint = np.full(gray.shape, 255, np.uint8)
    if sample.shape[2] == 4:
        footprint = cv.threshold(sample[:, :, 3], 0, 255, cv.THRESH_BINARY)[1]
    if not footprint.any():
        raise ValueError("Empty template")
    r["sample"], r["footprint"] = gray, footprint
    if kind == "orb":
        r["features"] = features(gray)
        if r["features"][1] is None:
            raise ValueError("Template lacks ORB features")
    elif gray.std() < 1 or not 0 < r.get("threshold", .88) <= 1:
        raise ValueError("Check template contrast and threshold")
    return r


def features(gray):
    return cv.ORB_create(2000, edgeThreshold=12).detectAndCompute(gray, None)


def orb_mask(gray, r):
    empty = np.zeros_like(gray)
    a, desc = r["features"]
    b, target = features(gray)
    if target is None or len(target) < 2:
        return empty
    good = [m for m, n in cv.BFMatcher(cv.NORM_HAMMING).knnMatch(desc, target, k=2)
            if m.distance < .75 * n.distance]
    minimum = max(4, r.get("min_inliers", 10))
    if len(good) < minimum:
        return empty
    src = np.float32([a[m.queryIdx].pt for m in good])
    dst = np.float32([b[m.trainIdx].pt for m in good])
    matrix, valid = cv.estimateAffinePartial2D(src, dst, method=cv.RANSAC)
    if matrix is None or valid.sum() < max(minimum, .55 * len(good)):
        return empty
    return cv.warpAffine(r["footprint"], matrix, gray.shape[::-1], flags=cv.INTER_NEAREST)


def template_mask(gray, r):
    mask = np.zeros_like(gray)
    limit = r.get("limit", 5)
    candidates = []
    for scale in r.get("scales", [1]):
        h, w = (round(n * scale) for n in r["sample"].shape)
        if min(w, h) < 2 or h > gray.shape[0] or w > gray.shape[1]:
            continue
        sample = cv.resize(r["sample"], (w, h))
        if sample.std() < 1:
            continue
        scores = cv.matchTemplate(gray, sample, cv.TM_CCOEFF_NORMED)
        for _ in range(limit):
            _, score, _, (x, y) = cv.minMaxLoc(scores)
            if score < r.get("threshold", .88):
                break
            candidates.append((score, x, y, w, h))
            scores[max(0,y-h//2):y+h//2+1, max(0,x-w//2):x+w//2+1] = -1
    occupied = np.zeros_like(mask)
    count = 0
    for _, x, y, w, h in sorted(candidates, reverse=True):
        region = np.s_[y:y+h, x:x+w]
        if occupied[region].mean() > .3:
            continue
        occupied[region] = 1
        mask[region] |= cv.resize(r["footprint"], (w, h), interpolation=cv.INTER_NEAREST)
        count += 1
        if count >= limit:
            break
    return mask


def detect(image, r, alpha=None):
    kind = r["type"]
    if kind == "gradient_astroid":
        return detect_astroid(image, r, alpha)
    if kind in ("template", "orb"):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        return (orb_mask if kind == "orb" else template_mask)(gray, r)
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    selected = cv.inRange(hsv, tuple(r["low"]), tuple(r["high"]))
    mask = np.zeros_like(selected)
    contours, _ = cv.findContours(selected, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv.contourArea(c)
        if not r.get("min_area", 1) <= area <= r.get("max_area", mask.size):
            continue
        if kind == "contour":
            perimeter = cv.arcLength(c, True)
            if not perimeter or 4*np.pi*area/perimeter**2 < r.get("min_circularity", 0):
                continue
        cv.drawContours(mask, [c], -1, 255, cv.FILLED)
    return mask & selected if kind == "color" else mask


def write(path, image):
    path.write_bytes(cv.imencode(".png", image)[1].tobytes())


def process(preview=False):
    config = json.loads(Path("templates/rules.json").read_text(encoding="utf-8-sig"))
    rules = [prepare(r) for r in config["rules"] if r.get("enabled", True)]
    out = Path("output")
    (out / "masks").mkdir(parents=True, exist_ok=True)
    report = []
    if not rules:
        print("No active rules. Enable a rule in templates/rules.json.")
    for path in sorted(Path("input").iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        row = {"file": path.name, "edited": False, "pixels_by_rule": []}
        report.append(row)
        try:
            original = read(path)
        except (ValueError, OSError, cv.error) as exc:
            row["error"] = str(exc)
            continue
        image = original[:, :, :3].copy()
        mask = np.zeros(image.shape[:2], np.uint8)
        for r in rules:
            part = detect(image, r, original[:, :, 3] if original.shape[2] == 4 else None)
            if r.get("padding", 0):
                part = cv.dilate(part, None, iterations=r["padding"])
            row["pixels_by_rule"].append([r["type"], cv.countNonZero(part)])
            mask |= part
        pixels = cv.countNonZero(mask)
        name = path.name + ".png"
        write(out / "masks" / name, mask)
        if pixels > mask.size * config.get("max_mask_fraction", .35):
            row["skipped"] = "mask too large"
        elif pixels and not preview:
            original[:, :, :3] = cv.inpaint(image, mask, config.get("radius", 3), cv.INPAINT_TELEA)
            row["edited"] = True
        if not preview:
            write(out / name, original)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    process(parser.parse_args().preview)
