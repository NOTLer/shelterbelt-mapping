#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Пайплайн: Sentinel-2 (B04, B08) -> NDVI -> стек (NDVI + маска) -> патчи -> YOLO-seg датасет.

Структура папок (как у вас уже сделано для 2025_09):
    data/raw/<month>/tiles/B02/part_N.tif
    data/raw/<month>/tiles/B04/part_N.tif
    data/raw/<month>/tiles/B08/part_N.tif
    data/raw/<month>/tiles/part_N_mask.tif      <- маска, нарисованная вручную в QGIS

Порядок запуска:
    1) python yolo.py templates
       -> создаёт пустые (нулевые) part_N_mask.tif там, где маски ещё нет,
          с тем же CRS/transform/размером, что у part_N.tif (B02).
    2) Откройте созданные шаблоны в QGIS поверх соответствующих тайлов
       и нарисуйте маску для РЕФЕРЕНСНОГО месяца (например, 2025_09).
       Сохраните в тот же файл part_N_mask.tif.
    3) python yolo.py propagate_masks
       -> копирует маски с референсного месяца на все остальные месяцы.
       (только если целевая маска отсутствует)
    4) python yolo.py ndvi
       -> считает NDVI = (B08-B04)/(B08+B04) для всех part_N всех месяцев.
    5) python yolo.py stack
       -> собирает NDVI (канал 1) + маска (канал 2) в один part_N_stack.tif.
    6) python yolo.py patchify
       -> режет все part_N_stack.tif на патчи PATCH_SIZE x PATCH_SIZE,
          сохраняет NDVI-патч как 8-битный PNG и строит YOLO-seg разметку.

    Либо одной командой: python yolo.py all
    (шаги propagate_masks/stack/patchify сами пропустят тайлы, где масок нет).
"""

import argparse
import random
import re
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window

# ============================================================================
# НАСТРОЙКИ — поправьте под себя
# ============================================================================
BASE_DIR = Path("data/raw")
MONTHS = ["2025_05", "2025_06", "2025_07", "2025_08", "2025_09"]

REFERENCE_MONTH = "2025_09"  # месяц, с которого копируются маски

PATCH_SIZE = 512  # размер патча в пикселях
STRIDE = 512  # шаг между патчами (= PATCH_SIZE -> без перекрытия)
DROP_PARTIAL = True  # отбрасывать патчи, которые выходят за край тайла
VAL_RATIO = 0.2  # доля патчей, уходящих в val
MIN_CONTOUR_AREA = 8  # минимальная площадь контура маски в пикселях (фильтр шума)
RANDOM_SEED = 42

OUT_DIR = BASE_DIR.parent / "yolo_dataset"  # куда складывать готовый датасет

NODATA_NDVI = -9999.0
EPS = 1e-6


# ============================================================================
# Пути
# ============================================================================
def tiles_dir(month):
    return BASE_DIR / month / "tiles"


def band_path(month, band, part):
    return tiles_dir(month) / band / f"part_{part}.tif"


def mask_path(month, part):
    return tiles_dir(month) / f"part_{part}_mask.tif"


def ndvi_path(month, part):
    return tiles_dir(month) / f"part_{part}_ndvi.tif"


def stack_path(month, part):
    return tiles_dir(month) / f"part_{part}_stack.tif"


def discover_parts(month):
    """Сканирует tiles/B02 и находит номера всех part_N для месяца."""
    b02_dir = tiles_dir(month) / "B02"
    if not b02_dir.exists():
        return []
    parts = []
    for f in b02_dir.glob("part_*.tif"):
        m = re.match(r"part_(\d+)\.tif$", f.name)
        if m:
            parts.append(int(m.group(1)))
    return sorted(parts)


# ============================================================================
# 1) Шаблоны масок для ручной разметки
# ============================================================================
def make_templates():
    """Создаёт пустые шаблоны масок для всех месяцев, где маска отсутствует."""
    created, skipped = 0, 0
    for month in MONTHS:
        for part in discover_parts(month):
            mpath = mask_path(month, part)
            if mpath.exists():
                skipped += 1
                continue
            b02 = band_path(month, "B02", part)
            if not b02.exists():
                continue
            with rasterio.open(b02) as src:
                profile = src.profile.copy()
                profile.update(count=1, dtype="uint8", nodata=0)
                empty = np.zeros((src.height, src.width), dtype="uint8")
            mpath.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(mpath, "w", **profile) as dst:
                dst.write(empty, 1)
            print(f"[templates] создан шаблон: {mpath}")
            created += 1
    print(f"\nГотово. Новых шаблонов: {created}, уже было: {skipped}.")
    print("Откройте part_N_mask.tif для РЕФЕРЕНСНОГО месяца в QGIS и нарисуйте маску.")


# ============================================================================
# 2) Автоматическое копирование масок с референсного месяца
# ============================================================================
def propagate_masks():
    """
    Копирует маски с референсного месяца на все остальные месяцы.
    Копирует только если целевая маска отсутствует.
    """
    ref_month = REFERENCE_MONTH
    copied, skipped, missing_ref = 0, 0, 0

    # Проверяем наличие референсного месяца в списке
    if ref_month not in MONTHS:
        print(f"[propagate] ОШИБКА: {ref_month} не найден в MONTHS!")
        return

    # Получаем список частей для референсного месяца
    ref_parts = discover_parts(ref_month)
    if not ref_parts:
        print(f"[propagate] В {ref_month} не найдено part_*.tif!")
        return

    print(
        f"[propagate] Референсный месяц: {ref_month}, найдено частей: {len(ref_parts)}"
    )

    for part in ref_parts:
        ref_mask = mask_path(ref_month, part)
        if not ref_mask.exists():
            print(f"[propagate] Пропуск: маска референса {ref_mask} не существует")
            missing_ref += 1
            continue

        # Загружаем референсную маску один раз
        with rasterio.open(ref_mask) as src:
            mask_data = src.read(1)
            profile = src.profile.copy()

        # Копируем на все остальные месяцы
        for month in MONTHS:
            if month == ref_month:
                continue  # пропускаем референсный месяц

            target = mask_path(month, part)
            if target.exists():
                skipped += 1
                continue

            # Проверяем, что целевой месяц существует и имеет тайлы
            if not tiles_dir(month).exists():
                print(f"[propagate] Пропуск: {month} не существует")
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(target, "w", **profile) as dst:
                dst.write(mask_data, 1)
            print(f"[propagate] Копировано: {target}")
            copied += 1

    print(
        f"\n[propagate] Готово. Скопировано масок: {copied}, "
        f"пропущено (уже есть): {skipped}, "
        f"отсутствует референсная маска: {missing_ref}"
    )
    print(f"Теперь можно запустить шаг ndvi, stack и patchify.")


# ============================================================================
# 3) NDVI
# ============================================================================
def compute_ndvi():
    for month in MONTHS:
        for part in discover_parts(month):
            b04 = band_path(month, "B04", part)
            b08 = band_path(month, "B08", part)
            if not (b04.exists() and b08.exists()):
                print(f"[ndvi] пропуск {month} part_{part}: нет B04 или B08")
                continue

            with rasterio.open(b04) as src4, rasterio.open(b08) as src8:
                red = src4.read(1).astype("float32")
                nir = src8.read(1).astype("float32")
                nodata4, nodata8 = src4.nodata, src8.nodata
                profile = src4.profile.copy()

            denom = nir + red
            ndvi = np.where(denom == 0, 0, (nir - red) / (denom + EPS))
            ndvi = np.clip(ndvi, -1.0, 1.0)
            if nodata4 is not None:
                ndvi = np.where(red == nodata4, NODATA_NDVI, ndvi)
            if nodata8 is not None:
                ndvi = np.where(nir == nodata8, NODATA_NDVI, ndvi)

            profile.update(count=1, dtype="float32", nodata=NODATA_NDVI)
            out_path = ndvi_path(month, part)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(ndvi.astype("float32"), 1)
            print(f"[ndvi] {out_path}")


# ============================================================================
# 4) Стек NDVI + маска (2 канала)
# ============================================================================
def make_stacks():
    for month in MONTHS:
        for part in discover_parts(month):
            npath, mpath = ndvi_path(month, part), mask_path(month, part)
            if not npath.exists():
                print(f"[stack] пропуск {month} part_{part}: нет NDVI (шаг ndvi)")
                continue
            if not mpath.exists():
                print(
                    f"[stack] пропуск {month} part_{part}: нет маски (нарисуйте в QGIS или скопируйте через propagate_masks)"
                )
                continue

            with rasterio.open(npath) as src_n:
                ndvi = src_n.read(1)
                profile = src_n.profile.copy()
            with rasterio.open(mpath) as src_m:
                mask = src_m.read(1)
                if (src_m.width, src_m.height) != (profile["width"], profile["height"]):
                    raise ValueError(
                        f"Размер маски {mpath} не совпадает с NDVI {npath}: "
                        f"{(src_m.width, src_m.height)} vs "
                        f"{(profile['width'], profile['height'])}"
                    )

            profile.update(count=2, dtype="float32", nodata=NODATA_NDVI)
            out_path = stack_path(month, part)
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(ndvi.astype("float32"), 1)
                dst.write(mask.astype("float32"), 2)
                dst.set_band_description(1, "NDVI")
                dst.set_band_description(2, "mask")
            print(f"[stack] {out_path}")


# ============================================================================
# 5) Патчи + YOLO-seg разметка
# ============================================================================
def ndvi_to_uint8(ndvi, nodata=NODATA_NDVI):
    valid = ndvi != nodata
    img = np.zeros_like(ndvi, dtype="uint8")
    scaled = (np.clip(ndvi, -1, 1) + 1) / 2 * 255
    img[valid] = scaled[valid].astype("uint8")
    return img


def collect_classes():
    """Собирает все ненулевые значения пикселей масок по всем месяцам/частям."""
    classes = set()
    for month in MONTHS:
        for part in discover_parts(month):
            mpath = mask_path(month, part)
            if not mpath.exists():
                continue
            with rasterio.open(mpath) as src:
                vals = np.unique(src.read(1))
            classes.update(int(v) for v in vals if v != 0)
    return sorted(classes)


def mask_to_polygons(mask_patch, class_map, min_area=MIN_CONTOUR_AREA):
    """class_map: {исходное значение пикселя -> 0-индексированный id класса YOLO}"""
    polys = []
    present = set(int(v) for v in np.unique(mask_patch) if v != 0)
    for raw_val in present:
        if raw_val not in class_map:
            continue
        cls = class_map[raw_val]
        binary = (mask_patch == raw_val).astype("uint8")
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area or len(cnt) < 3:
                continue
            polys.append((cls, cnt))
    return polys


def write_data_yaml(class_map):
    yaml_path = OUT_DIR / "data.yaml"
    if class_map:
        names = {idx: f"class_{raw}" for raw, idx in class_map.items()}
    else:
        names = {0: "class_0"}
    lines = [
        f"path: {OUT_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for cid in sorted(names):
        lines.append(f"  {cid}: {names[cid]}")
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[patchify] data.yaml записан: {yaml_path}")
    print("Переименуйте class_<raw> в реальные названия классов перед обучением.")


def patchify():
    random.seed(RANDOM_SEED)
    img_train = OUT_DIR / "images" / "train"
    img_val = OUT_DIR / "images" / "val"
    lbl_train = OUT_DIR / "labels" / "train"
    lbl_val = OUT_DIR / "labels" / "val"
    for d in (img_train, img_val, lbl_train, lbl_val):
        d.mkdir(parents=True, exist_ok=True)

    raw_classes = collect_classes()
    class_map = {raw: idx for idx, raw in enumerate(raw_classes)}
    print(f"[patchify] найдено классов в масках: {class_map}")

    n_total, n_with_objects = 0, 0
    for month in MONTHS:
        for part in discover_parts(month):
            spath = stack_path(month, part)
            if not spath.exists():
                print(f"[patchify] пропуск {month} part_{part}: нет стека (шаг stack)")
                continue

            with rasterio.open(spath) as src:
                h, w = src.height, src.width
                for row in range(0, h, STRIDE):
                    for col in range(0, w, STRIDE):
                        win_h = min(PATCH_SIZE, h - row)
                        win_w = min(PATCH_SIZE, w - col)
                        if DROP_PARTIAL and (win_h < PATCH_SIZE or win_w < PATCH_SIZE):
                            continue

                        window = Window(col, row, win_w, win_h)
                        data = src.read(window=window)  # (2, win_h, win_w)
                        ndvi_patch, mask_patch = data[0], data[1].astype("int32")

                        # Пропускаем патчи, где маска пустая (только фон)
                        if np.all(mask_patch == 0):
                            continue

                        is_val = random.random() < VAL_RATIO
                        img_dir = img_val if is_val else img_train
                        lbl_dir = lbl_val if is_val else lbl_train

                        name = f"{month}_part{part}_r{row}_c{col}"
                        img = ndvi_to_uint8(ndvi_patch)
                        cv2.imwrite(str(img_dir / f"{name}.png"), img)

                        polys = mask_to_polygons(mask_patch, class_map)
                        ph, pw = mask_patch.shape
                        lines = []
                        for cls, cnt in polys:
                            pts = cnt.reshape(-1, 2).astype("float64")
                            pts[:, 0] /= pw
                            pts[:, 1] /= ph
                            coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
                            lines.append(f"{cls} {coords}")

                        (lbl_dir / f"{name}.txt").write_text(
                            "\n".join(lines), encoding="utf-8"
                        )

                        n_total += 1
                        if lines:
                            n_with_objects += 1

    print(f"\nГотово. Патчей создано: {n_total}, с объектами на них: {n_with_objects}.")
    write_data_yaml(class_map)


# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "step",
        choices=["templates", "propagate_masks", "ndvi", "stack", "patchify", "all"],
    )
    args = parser.parse_args()

    steps = {
        "templates": make_templates,
        "propagate_masks": propagate_masks,
        "ndvi": compute_ndvi,
        "stack": make_stacks,
        "patchify": patchify,
    }

    if args.step == "all":
        for name in ("templates", "propagate_masks", "ndvi", "stack", "patchify"):
            print(f"\n===== ШАГ: {name} =====")
            steps[name]()
    else:
        steps[args.step]()


if __name__ == "__main__":
    main()
