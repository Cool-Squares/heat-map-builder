"""The Web Mercator pixel grid the map is built on, and the 8-bit temperature encoding."""

import math

import numpy as np
from rasterio.transform import Affine


ORIGIN = 20037508.342789244
TILE = 256
MIN_C = 0.0
STEP_C = 0.25


class Grid:
    def __init__(self, border_3857: dict, zoom: int) -> None:
        self.res = 2 * ORIGIN / (TILE * 2 ** zoom)
        coords = np.array([pt for ring in border_3857["coordinates"] for pt in ring])
        minx, miny = coords.min(axis=0)
        maxx, maxy = coords.max(axis=0)
        self.px0 = math.floor((minx + ORIGIN) / self.res / TILE) * TILE
        self.py0 = math.floor((ORIGIN - maxy) / self.res / TILE) * TILE
        px1 = math.ceil((maxx + ORIGIN) / self.res / TILE) * TILE
        py1 = math.ceil((ORIGIN - miny) / self.res / TILE) * TILE
        self.width = px1 - self.px0
        self.height = py1 - self.py0
        self.transform = Affine(self.res, 0, -ORIGIN + self.px0 * self.res, 0, -self.res, ORIGIN - self.py0 * self.res)

    def window(self, bounds: tuple[float, float, float, float]) -> tuple[int, int, int, int] | None:
        minx, miny, maxx, maxy = bounds
        col0 = max(0, math.floor((minx + ORIGIN) / self.res) - self.px0)
        col1 = min(self.width, math.ceil((maxx + ORIGIN) / self.res) - self.px0)
        row0 = max(0, math.floor((ORIGIN - maxy) / self.res) - self.py0)
        row1 = min(self.height, math.ceil((ORIGIN - miny) / self.res) - self.py0)
        if col1 <= col0 or row1 <= row0:
            return None
        return row0, col0, row1 - row0, col1 - col0


def encode(celsius: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        values = np.clip(np.rint((celsius - MIN_C) / STEP_C) + 1, 1, 255)
    return np.where(np.isnan(celsius), 0, values).astype(np.uint8)


def decode(values: np.ndarray) -> np.ndarray:
    return np.where(values == 0, np.nan, MIN_C + (values.astype(np.float32) - 1) * STEP_C).astype(np.float32)
