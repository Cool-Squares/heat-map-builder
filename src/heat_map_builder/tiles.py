"""Cut the temperature map into a pyramid of 256 px PNG web-map tiles."""

import math
import shutil
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from .grid import TILE, Grid, encode
from .log import log


def halve(values: np.ndarray, px0: int, py0: int) -> tuple[np.ndarray, int, int]:
    left, top = px0 % 2, py0 % 2
    right, bottom = (values.shape[1] + left) % 2, (values.shape[0] + top) % 2
    padded = np.pad(values, ((top, bottom), (left, right)), constant_values=np.nan)
    h, w = padded.shape[0] // 2, padded.shape[1] // 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        smaller = np.nanmean(padded.reshape(h, 2, w, 2), axis=(1, 3))
    return smaller.astype(np.float32), (px0 - left) // 2, (py0 - top) // 2


def write_tiles(
    values: np.ndarray, px0: int, py0: int, zoom: int, out_dir: Path
) -> tuple[list[str], int]:
    tx0, ty0 = px0 // TILE, py0 // TILE
    tx1 = math.ceil((px0 + values.shape[1]) / TILE)
    ty1 = math.ceil((py0 + values.shape[0]) / TILE)
    canvas = np.full(((ty1 - ty0) * TILE, (tx1 - tx0) * TILE), np.nan, dtype=np.float32)
    ox, oy = px0 - tx0 * TILE, py0 - ty0 * TILE
    canvas[oy : oy + values.shape[0], ox : ox + values.shape[1]] = values
    written: list[str] = []
    total = 0
    for ty in range(ty0, ty1):
        for tx in range(tx0, tx1):
            r, c = (ty - ty0) * TILE, (tx - tx0) * TILE
            tile = encode(canvas[r : r + TILE, c : c + TILE])
            if not tile.any():
                continue
            path = out_dir / str(zoom) / str(tx) / f"{ty}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(tile, "L").save(path, optimize=True, transparency=0)
            total += path.stat().st_size
            written.append(f"{tx}/{ty}")
    return written, total


def write_pyramid(
    celsius: np.ndarray, grid: Grid, out_dir: Path, min_zoom: int, max_zoom: int
) -> tuple[dict[str, list[str]], int]:
    """Write tiles for zoom max_zoom down to min_zoom into out_dir, replacing whatever an earlier run left there."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tiles: dict[str, list[str]] = {}
    total = 0
    values, px0, py0 = celsius, grid.px0, grid.py0
    for zoom in range(max_zoom, min_zoom - 1, -1):
        if zoom < max_zoom:
            values, px0, py0 = halve(values, px0, py0)
        written, size = write_tiles(values, px0, py0, zoom, out_dir)
        tiles[str(zoom)] = sorted(written)
        total += size
        log(f"z{zoom}: {len(written)} tiles, {size / 1e6:.1f} MB")
    return tiles, total
