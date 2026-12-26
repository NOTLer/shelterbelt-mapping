import numpy as np
import torch
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, features=(64, 128, 256, 512)):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        for feature in features:
            self.encoder.append(DoubleConv(in_channels, feature))
            in_channels = feature

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for feature in reversed(features):
            self.upconvs.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            self.decoders.append(DoubleConv(feature * 2, feature))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        skip_connections = []

        for encoder in self.encoder:
            x = encoder(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(len(self.upconvs)):
            x = self.upconvs[idx](x)
            skip = skip_connections[idx]

            if x.shape != skip.shape:
                x = nn.functional.interpolate(
                    x, size=skip.shape[2:], mode="bilinear", align_corners=True
                )

            x = torch.cat([skip, x], dim=1)
            x = self.decoders[idx](x)

        x = self.final_conv(x)
        return self.sigmoid(x)


def compute_morphometry(mask, pixel_size_m=10):
    area_px = np.sum(mask)
    area_m2 = area_px * (pixel_size_m**2)

    if area_px == 0:
        return {"area_m2": 0.0, "width_m": 0.0, "length_m": 0.0, "density": 0.0}

    skeleton = skeletonize(mask)
    skeleton_length_px = np.sum(skeleton)
    length_m = skeleton_length_px * pixel_size_m

    distance_map = distance_transform_edt(mask)
    skeleton_coords = np.column_stack(np.where(skeleton))

    if len(skeleton_coords) > 10:
        widths = [distance_map[y, x] * 2 for y, x in skeleton_coords]
        width_px = np.mean(widths)
        width_m = width_px * pixel_size_m
    else:
        width_px = 0.0
        width_m = 0.0

    if width_px > 0 and skeleton_length_px > 0:
        ideal_area_px = width_px * skeleton_length_px
        density = area_px / ideal_area_px if ideal_area_px > 0 else 0.0
    else:
        y_coords, x_coords = np.where(mask)
        if len(y_coords) > 0 and len(x_coords) > 0:
            bbox_area_px = (np.max(y_coords) - np.min(y_coords)) * (
                np.max(x_coords) - np.min(x_coords)
            )
            density = area_px / bbox_area_px if bbox_area_px > 0 else 0.0
        else:
            density = 0.0

    return {
        "area_m2": round(area_m2, 2),
        "width_m": round(min(width_m, 60.0), 2),
        "length_m": round(length_m, 2),
        "density": round(min(density, 1.0), 4),
    }


# ============================================================
# 6. ОЦЕНКА КАЧЕСТВА + КООРДИНАТЫ + МОРФОМЕТРИЯ
# ============================================================


def analyze_forest_quality(
    mask, ndvi_image, transform, crs, min_area=100, pixel_size_m=10
):
    labeled_mask = label(mask, connectivity=2)
    props = regionprops(labeled_mask)

    results = []

    has_georef = crs is not None and not transform.is_identity

    transformer = None
    if has_georef:
        try:
            crs_code = crs.to_epsg() if hasattr(crs, "to_epsg") else None
            if crs_code:
                transformer = Transformer.from_crs(
                    f"EPSG:{crs_code}", "EPSG:4326", always_xy=True
                )
            else:
                transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        except (ValueError, RuntimeError):
            transformer = None

    for prop in props:
        if prop.area < min_area:
            continue

        y_min, x_min, y_max, x_max = prop.bbox
        strip_mask = np.pad(prop.image, 1)
        ndvi_values = ndvi_image[prop.slice][prop.image]
        mean_ndvi = float(np.mean(ndvi_values))

        if has_georef and transformer is not None:
            cy, cx = prop.centroid
            centroid_x, centroid_y = transform * (cx + 0.5, cy + 0.5)
            centroid_lon, centroid_lat = transformer.transform(centroid_x, centroid_y)
        else:
            centroid_lon, centroid_lat = None, None

        if mean_ndvi > 0.6:
            quality = "Good"
            color = "green"
        elif mean_ndvi > 0.4:
            quality = "Satisfactory"
            color = "yellow"
        elif mean_ndvi > 0.2:
            quality = "Poor"
            color = "orange"
        else:
            quality = "Dry / Dead"
            color = "red"

        morph = compute_morphometry(strip_mask, pixel_size_m)

        results.append(
            {
                "id": prop.label,
                "bbox_pixels": (x_min, y_min, x_max, y_max),
                "area_m2": morph["area_m2"],
                "width_m": morph["width_m"],
                "length_m": morph["length_m"],
                "density": morph["density"],
                "mean_ndvi": mean_ndvi,
                "quality": quality,
                "color": color,
                "centroid_lon": centroid_lon,
                "centroid_lat": centroid_lat,
                "has_georef": has_georef,
            }
        )

    return results


def load_model(path):
    from model import UNet as ReportUNet

    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    net = UNet() if "final_conv.weight" in state else ReportUNet()
    net.load_state_dict(state)
    return net.eval().to("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def analyze(path, model, output):
    import rasterio
    from PIL import Image

    from belts import patches

    with rasterio.open(path) as src:
        if (
            src.count != 4
            or src.width * src.height > 4096**2
            or not src.crs
            or not src.crs.is_projected
            or src.crs.linear_units != "metre"
            or not np.isclose(src.res[0], src.res[1])
            or src.transform.b
            or src.transform.d
        ):
            raise ValueError(
                "Нужен четырёхканальный GeoTIFF до 16 Мп с квадратными пикселями в метрической проекции"
            )
        mask = np.zeros(src.shape, dtype=bool)
        for window, batch, valid in patches(src):
            prob = model(batch.to(next(model.parameters()).device))[0, 0].cpu().numpy()
            mask[window.toslices()] = valid & (
                prob[: window.height, : window.width] > 0.5
            )
        data = src.read(out_dtype="float32", masked=True).filled(np.nan)
        items = analyze_forest_quality(
            mask, data[3], src.transform, src.crs, pixel_size_m=src.res[0]
        )
        rgb = np.nan_to_num(data[:3].transpose(1, 2, 0))
        low, high = np.percentile(rgb, [2, 98])
        rgb = np.clip((rgb - low) / max(high - low, 1e-6) * 255, 0, 255).astype("uint8")
        overlay = rgb.copy()
        overlay[mask] = [214, 255, 72]
        ndvi = np.clip((np.nan_to_num(data[3]) + 1) / 2, 0, 1)
        vegetation = np.stack(
            [215 - 185 * ndvi, 158 + 40 * ndvi, 90 - 30 * ndvi], axis=-1
        ).astype("uint8")
        for item in items:
            x, y, right, bottom = item["bbox_pixels"]
            box = (
                max(0, x - 48),
                max(0, y - 48),
                min(src.width, right + 48),
                min(src.height, bottom + 48),
            )
            for name, layer in [("rgb", rgb), ("mask", overlay), ("ndvi", vegetation)]:
                Image.fromarray(layer).crop(box).save(
                    output / f"{item['id']}-{name}.png"
                )
        return items
