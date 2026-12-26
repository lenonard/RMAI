import json
from pathlib import Path
import cv2
import numpy as np

def process():
    out = Path("output")
    out.mkdir(exist_ok=True)
    template = cv2.imread("templates/watermark.png", cv2.IMREAD_GRAYSCALE)
    if template is None or template.std() < 1:
        raise SystemExit("Provide a nonconstant templates/watermark.png")
    report = []
    for p in sorted(Path("input").iterdir()):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        img = cv2.imread(str(p))
        if img is None:
            report.append({"file": p.name, "error": "decode failed"})
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = template.shape
        score = None
        if h <= gray.shape[0] and w <= gray.shape[1]:
            response = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x,y) = cv2.minMaxLoc(response)
            if score >= 0.85:
                mask = np.zeros(gray.shape, np.uint8)
                mask[y:y+h, x:x+w] = 255
                img = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
        if not cv2.imwrite(str(out / (p.name + ".png")), img):
            raise RuntimeError("Image write failed")
        report.append({"file": p.name, "match_score": score, "edited": score is not None and score >= 0.85, "synthid": "unknown"})
    (out / "report.json").write_text(json.dumps(report, indent=2))
if __name__ == "__main__":
    process()
