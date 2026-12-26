import unittest

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import from_origin

from analysis import analyze_forest_quality


class ForestObjects(unittest.TestCase):
    def test_threshold_and_coordinates(self):
        mask = np.zeros((32, 32), dtype=bool)
        mask[1:11, 1:11] = True
        mask[20:29, 20:31] = True
        transform = from_origin(500000, 5000000, 10, 10)
        (item,) = analyze_forest_quality(
            mask, np.full(mask.shape, 0.75), transform, CRS.from_epsg(32637)
        )
        self.assertEqual(item["area_m2"], 10000)
        self.assertEqual(item["quality"], "Good")
        self.assertAlmostEqual(item["centroid_lon"], 39.00076, places=4)

    def test_empty_scene(self):
        empty = np.zeros((32, 32))
        self.assertEqual(
            analyze_forest_quality(empty, empty, from_origin(0, 0, 10, 10), None), []
        )
