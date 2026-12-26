"""Сегментация лесополос на сетке Sentinel-2."""

import argparse
import csv
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from model import UNet, bce_dice_loss


def prepare(folder, output):
    bands = []
    for name in ("B04", "B03", "B02", "B08"):
        with rasterio.open(folder / f"{name}.tif") as src:
            grid = (src.crs, src.transform, src.shape)
            if bands and grid != reference:
                raise ValueError(f"{name}: несовпадение сеток")
            reference = grid
            profile = src.profile
            bands.append(src.read(1, masked=True).astype("float32").filled(np.nan))
    red, green, blue, nir = bands
    ndvi = np.full_like(red, np.nan)
    np.divide(nir - red, nir + red, out=ndvi, where=(nir + red) > 0)
    with rasterio.open(
        output,
        "w",
        **dict(profile, driver="GTiff", count=4, dtype="float32", nodata=np.nan),
    ) as dst:
        dst.write(np.stack([red, green, blue, ndvi]))
        dst.descriptions = ("Red", "Green", "Blue", "NDVI")


def patches(src, size=512):
    if src.count != 4:
        raise ValueError("Ожидаются R, G, B, NDVI")
    for y in range(0, src.height, size):
        for x in range(0, src.width, size):
            window = Window(x, y, min(size, src.width - x), min(size, src.height - y))
            data = src.read(window=window, out_dtype="float32", masked=True).filled(
                np.nan
            )
            valid = np.isfinite(data).all(axis=0)
            data[:, ~valid] = 0
            data[:3] = np.clip(data[:3] / 10000, 0, 1)
            data[3] = np.clip((data[3] + 1) / 2, 0, 1)
            padded = np.zeros((4, size, size), dtype="float32")
            padded[:, : window.height, : window.width] = data
            yield window, torch.from_numpy(padded[None]), valid


def train(model, folder, epochs, output):
    pairs = [
        (p, folder / "masks" / p.name)
        for p in sorted((folder / "images").glob("*.tif"))
    ]
    if not pairs or epochs < 1:
        raise ValueError("Нужны изображения и минимум одна эпоха")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for epoch in range(epochs):
        losses = []
        for image, target in pairs:
            with rasterio.open(image) as src, rasterio.open(target) as mask:
                if (src.shape, src.crs, src.transform) != (
                    mask.shape,
                    mask.crs,
                    mask.transform,
                ):
                    raise ValueError(f"Проверьте сетку {target}")
                for window, batch, valid in patches(src):
                    truth = mask.read(1, window=window, masked=True)
                    valid &= ~np.ma.getmaskarray(truth)
                    if not valid.any():
                        continue
                    optimizer.zero_grad()
                    prediction = model(batch.to(next(model.parameters()).device))[
                        0, 0, : window.height, : window.width
                    ]
                    labels = torch.tensor(
                        truth.data[valid] > 0,
                        device=prediction.device,
                        dtype=torch.float32,
                    )
                    loss = bce_dice_loss(
                        prediction[torch.as_tensor(valid, device=prediction.device)],
                        labels,
                    )
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.item())
        if not losses:
            raise ValueError("Нет валидных пикселей")
        print(f"Epoch {epoch + 1}: BCE + Dice loss = {np.mean(losses):.5f}")
        torch.save(model.state_dict(), output)


def inventory(mask, ndvi, transform, path, min_pixels):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["id", "x", "y", "area_m2", "width_m", "ndvi_min", "ndvi_mean", "ndvi_max"]
        )
        for region in regionprops(label(mask, connectivity=2), intensity_image=ndvi):
            if region.area < min_pixels:
                continue
            local = np.pad(region.image, 1)
            radius = distance_transform_edt(local)[skeletonize(local)]
            x, y = transform * (region.centroid[1] + 0.5, region.centroid[0] + 0.5)
            writer.writerow(
                [
                    region.label,
                    x,
                    y,
                    region.area * abs(transform.determinant),
                    2 * radius.mean() * abs(transform.a),
                    region.intensity_min,
                    region.intensity_mean,
                    region.intensity_max,
                ]
            )


@torch.inference_mode()
def predict(model, image, output, min_pixels):
    model.eval()
    with rasterio.open(image) as src:
        t = src.transform
        if (
            not src.crs
            or not src.crs.is_projected
            or src.crs.linear_units != "metre"
            or t.b
            or t.d
            or abs(t.a) != abs(t.e)
        ):
            raise ValueError(
                "Нужна метрическая проекция с квадратными пикселями без поворота"
            )
        mask = np.full(src.shape, 255, dtype="uint8")
        for window, batch, valid in patches(src):
            prob = model(batch.to(next(model.parameters()).device))[0, 0].cpu().numpy()
            mask[window.toslices()] = np.where(
                valid, prob[: window.height, : window.width] >= 0.5, 255
            )
        output.mkdir(exist_ok=True, parents=True)
        with rasterio.open(
            output / "mask.tif",
            "w",
            **dict(src.profile, count=1, dtype="uint8", nodata=255),
        ) as dst:
            dst.write(mask, 1)
        inventory(mask == 1, src.read(4), t, output / "belts.csv", min_pixels)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True, dest="command")
    prep = commands.add_parser("prepare")
    prep.add_argument("folder", type=Path)
    training = commands.add_parser("train")
    training.add_argument("folder", type=Path)
    training.add_argument("--epochs", type=int, default=1)
    inference = commands.add_parser("predict")
    inference.add_argument("image", type=Path)
    inference.add_argument("weights", type=Path)
    inference.add_argument("--min-pixels", type=int, default=100)
    for command in (prep, training, inference):
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.folder, args.output)
        return
    model = UNet().to("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "train":
        train(model, args.folder, args.epochs, args.output)
    else:
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        predict(model, args.image, args.output, args.min_pixels)


if __name__ == "__main__":
    main()
