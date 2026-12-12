"""Combine many scenes into one summer map: stack them, balance scene offsets, take the median, fill holes."""

import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .grid import Grid, decode
from .log import log
from .scene import read_scene
from .stac import Token, search_scenes


class NoUsableScenes(Exception):
    pass


def balanced_median(values: list[np.ndarray], ids: list[np.ndarray], count: np.ndarray, scenes: int, passes: int) -> np.ndarray:
    offsets = np.zeros(scenes, dtype=np.float32)
    result = np.full(count.shape, np.nan, dtype=np.float32)
    enough = np.zeros(scenes, dtype=bool)
    block = 128
    bins = 801
    for current in range(passes + 1):
        histogram = np.zeros(scenes * bins, dtype=np.int64)
        for r in range(0, count.shape[0], block):
            scene = np.stack([layer[r:r + block] for layer in ids])
            celsius = decode(np.stack([layer[r:r + block] for layer in values])) - offsets[scene]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                median = np.nanmedian(celsius, axis=0)
            result[r:r + block] = median
            if current < passes:
                residual = celsius - median[None]
                use = ~np.isnan(residual) & (count[r:r + block][None] >= 2)
                slot = np.clip(np.rint(residual[use] * 10).astype(np.int64) + bins // 2, 0, bins - 1)
                histogram += np.bincount(scene[use].astype(np.int64) * bins + slot, minlength=scenes * bins)
        if current == passes:
            break
        histogram = histogram.reshape(scenes, bins)
        hits = histogram.sum(axis=1)
        if current == 0:
            enough = hits > 5000
            if not enough.any():
                log("No scenes overlap enough to balance, keeping the plain median")
                break
        middle = np.argmax(histogram.cumsum(axis=1) >= (hits / 2)[:, None], axis=1)
        step = np.where(enough, (middle - bins // 2) / 10, 0).astype(np.float32)
        offsets += step
        offsets -= np.median(offsets[enough])
        log(f"Balancing pass {current + 1}/{passes}: largest change {np.abs(step).max():.2f} °C")
    log(f"Scene corrections: {offsets.min():+.1f} .. {offsets.max():+.1f} °C")
    return result


def summer_temperature(year: int, args: argparse.Namespace, grid: "Grid", inside: np.ndarray, bbox: list[float]) -> tuple[np.ndarray, int]:
    start, end = f"{year}-{args.from_day}", f"{year}-{args.to_day}"
    scenes = search_scenes(bbox, start, end, args.max_cloud)
    scenes.sort(key=lambda item: item["properties"]["datetime"])
    log(f"{len(scenes)} Landsat scenes {start} .. {end} with < {args.max_cloud:.0f} % cloud")
    if not scenes:
        raise NoUsableScenes(f"No scenes found for {year}")
    if len(scenes) > 255:
        raise NoUsableScenes(f"Too many scenes for 8-bit scene ids in {year}, narrow the date window or lower --max-cloud")

    token = Token()
    count = np.zeros((grid.height, grid.width), dtype=np.uint8)
    value_layers: list[np.ndarray] = []
    id_layers: list[np.ndarray] = []
    used = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(lambda item: read_scene(item, token, grid, inside), scenes)
        for index, (item, result) in enumerate(zip(scenes, results), start=1):
            log(f"[{index}/{len(scenes)}] {item['id']} ({item['properties']['eo:cloud_cover']:.0f} % cloud)")
            if result is None:
                continue
            row0, col0, values = result
            valid = values > 0
            if not valid.any():
                continue
            rows, cols = slice(row0, row0 + values.shape[0]), slice(col0, col0 + values.shape[1])
            counts = count[rows, cols]
            needed = int(counts[valid].max()) + 1
            while len(value_layers) < needed:
                value_layers.append(np.zeros((grid.height, grid.width), dtype=np.uint8))
                id_layers.append(np.zeros((grid.height, grid.width), dtype=np.uint8))
            for k in range(needed):
                selected = valid & (counts == k)
                if selected.any():
                    value_layers[k][rows, cols][selected] = values[selected]
                    id_layers[k][rows, cols][selected] = used
            counts[valid] += 1
            used += 1

    covered = count[inside]
    log(f"{used} scenes used; clear observations per pixel inside Czechia: "
        f"none {np.mean(covered == 0) * 100:.1f} %, median {np.median(covered):.0f}, max {covered.max()}")
    celsius = balanced_median(value_layers, id_layers, count, used, args.balance_passes)
    celsius[~inside] = np.nan
    return celsius, used


def fill_holes(celsius: np.ndarray, holes: np.ndarray, args: argparse.Namespace, grid: "Grid", inside: np.ndarray, bbox: list[float]) -> int:
    try:
        fallback, _ = summer_temperature(args.fill_year, args, grid, inside, bbox)
    except Exception as error:
        log(f"Skipping the fill from {args.fill_year}: {error}")
        return 0
    both = ~np.isnan(celsius) & ~np.isnan(fallback)
    if not both.any():
        log(f"Skipping the fill: {args.year} and {args.fill_year} share no clear pixels to match their temperatures")
        return 0
    shift = float(np.median(celsius[both] - fallback[both]))
    usable = holes & ~np.isnan(fallback)
    celsius[usable] = fallback[usable] + shift
    filled = int(usable.sum())
    log(f"Filled {filled / inside.sum() * 100:.1f} % of Czechia from {args.fill_year} (shifted {shift:+.1f} °C)")
    return filled
