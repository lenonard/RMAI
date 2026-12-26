import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np

from src.main import detect, prepare, process, read, write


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
