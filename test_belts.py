import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

from belts import inventory, patches, predict, prepare
from model import UNet, bce_dice_loss


class BeltTest(unittest.TestCase):
    def test_scene(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            transform = from_origin(400000, 5000000, 10, 10)
            for name, value in zip(
                ("B04", "B03", "B02", "B08"), (1000, 500, 300, 3000)
            ):
                with rasterio.open(
                    root / f"{name}.tif",
                    "w",
                    driver="GTiff",
                    width=17,
                    height=19,
                    count=1,
                    crs="EPSG:32637",
                    transform=transform,
                    dtype="uint16",
                    nodata=0,
                ) as dst:
                    pixels = np.full((19, 17), value, dtype="uint16")
                    pixels[0, 0] = 0
                    dst.write(pixels, 1)
            scene = root / "scene.tif"
            prepare(root, scene)
            with rasterio.open(scene) as src:
                _, batch, valid = next(patches(src, 32))
                self.assertFalse(valid[0, 0])
                np.testing.assert_allclose(batch[0, :, 1, 1], [0.1, 0.05, 0.03, 0.75])
                mask = np.zeros(src.shape, bool)
                mask[2:12, 1:11] = True
                mask[17, 16] = True
                inventory(mask, src.read(4), transform, root / "test.csv", 100)
            with (root / "test.csv").open() as f:
                (row,) = csv.DictReader(f)
                self.assertEqual(float(row["area_m2"]), 10000)
                self.assertEqual(float(row["ndvi_mean"]), 0.5)
            model = UNet(features=[4, 8])
            loss = bce_dice_loss(model(batch), torch.zeros_like(batch[:, :1]))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            predict(model, scene, root, 100)
            with rasterio.open(root / "mask.tif") as src:
                self.assertEqual(src.transform, transform)
                self.assertEqual(src.read(1)[0, 0], 255)
                self.assertEqual(src.shape, (19, 17))


if __name__ == "__main__":
    unittest.main()
