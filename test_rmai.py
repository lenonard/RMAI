import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import shutil

import cv2 as cv
import numpy as np

from src.main import detect, prepare, process, read, write

SPEC = Path(__file__).resolve().parent / "templates" / "sparkle-astroid.json"


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        Path("templates").mkdir()
        Path("input").mkdir()
        self.img = np.zeros((400, 500, 3), np.uint8)
        self.obj = np.random.default_rng(7).integers(0, 256, (120, 120, 3), dtype=np.uint8)
        write(Path("templates/a.png"), self.obj)

    def test_template(self):
        self.img[10:70, 10:70] = cv.resize(self.obj, (60, 60))
        self.img[100:220, 100:220] = self.obj
        rule = prepare(dict(type="template", file="a.png", scales=[.5, 1]))
        self.assertEqual(cv.countNonZero(detect(self.img, rule)), 18000)

    def test_orb(self):
        self.img[60:180, 90:210] = cv.rotate(self.obj, cv.ROTATE_90_CLOCKWISE)
        mask = detect(self.img, prepare(dict(type="orb", file="a.png")))
        self.assertGreater(mask[60:180, 90:210].mean(), 240)
        self.assertFalse(mask[250:].any())

    def test_batch(self):
        cv.circle(self.img, (50, 50), 20, (255,255,255), -1)
        self.img[100:120, 100:200] = 255
        self.img[150:170, 30:50] = (0,255,0)
        rules = [dict(type="color", low=[50,150,100], high=[70,255,255]),
                 dict(type="contour", low=[0,0,240], high=[179,20,255], min_circularity=.8)]
        Path("templates/rules.json").write_text(json.dumps(dict(rules=rules)))
        src = Path("input/a.png")
        write(src, self.img)
        write(Path("input/b.png"), np.zeros_like(self.img))
        write(Path("input/c.png"), np.full_like(self.img, (0,255,0)))
        process(True)
        self.assertFalse(Path("output/a.png.png").exists())
        self.assertEqual([r["edited"] for r in process()], [True, False, False])
        result = read(Path("output/a.png.png"))
        self.assertFalse(result[50,50].any() or result[160,40].any())
        self.assertTrue(result[110,150].all())
        np.testing.assert_array_equal(read(src), self.img)

    def test_gradient_astroid(self):
        shutil.copyfile(SPEC, "templates/sparkle-astroid.json")
        rule = prepare(dict(type="gradient_astroid", file="sparkle-astroid.json"))
        image = np.full((300, 400, 3), 220, np.uint8)
        truth = np.zeros(image.shape[:2], bool)
        for x, y, size in [(10, 30, 24), (150, 100, 96)]:
            # Independent parametric rendering with 4x antialiasing.
            theta = np.linspace(0, 2*np.pi, 3600)
            coords = np.stack([np.sign(np.cos(theta))*np.abs(np.cos(theta))**3.4,
                               np.sign(np.sin(theta))*np.abs(np.sin(theta))**3.4], axis=1)
            alpha = np.zeros((size*4, size*4), np.uint8)
            cv.fillPoly(alpha, [np.rint((coords+1)*(size*4-1)/2).astype(np.int32)], 255)
            alpha = cv.resize(alpha, (size, size), interpolation=cv.INTER_AREA)
            colors = np.stack([np.interp(np.linspace(0, 1, size), [0, .5, 1], c)
                               for c in [[215,228,240], [105,132,162], [145,82,30]]], axis=-1)
            blend = alpha[:, :, None]/255.
            image[y:y+size, x:x+size] = np.rint(blend*colors[None, :, :] + (1-blend)*220)
            truth[y:y+size, x:x+size] = alpha >= 128
            # Same gradient, incorrect geometry.
            image[200:200+size//2, x:x+size] = colors.astype(np.uint8)
        predicted = detect(image, rule) > 0
        self.assertGreater((predicted & truth).sum()/truth.sum(), .95)
        self.assertFalse(predicted[200:].any())
        self.assertTrue(predicted[30:54, 10:34].any())
        self.assertFalse(detect(np.flip(image, axis=1).copy(), rule).any())

    def test_astroid_alpha(self):
        shutil.copyfile(SPEC, "templates/sparkle-astroid.json")
        rule = prepare(dict(type="gradient_astroid", file="sparkle-astroid.json"))
        size = 97
        y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
        alpha = (np.abs(x)**(2/3.4) + np.abs(y)**(2/3.4) <= 1).astype(np.uint8)*255
        colors = np.stack([np.interp(np.linspace(0, 1, size), [0, .5, 1], c)
                           for c in [[215,228,240], [105,132,162], [145,82,30]]], axis=-1)
        image = np.broadcast_to(colors[None, :, :], (size,size,3)).astype(np.uint8).copy()
        predicted = detect(image, rule, alpha) > 0
        self.assertGreater(np.count_nonzero(predicted & (alpha>0))/np.count_nonzero(alpha), .95)
        self.assertFalse(detect(image, rule).any())
