"""The Web Mercator pixel grid the map is built on, and the 8-bit temperature encoding."""

import json
import math
from pathlib import Path

import numpy as np
from rasterio.transform import Affine

ORIGIN = 20037508.342789244
TILE = 256
MIN_C = 0.0
STEP_C = 0.25


class Grid:
    def __init__(self, border_3857: dict, zoom: int) -> None:
        self.res = 2 * ORIGIN / (TILE * 2**zoom)
        minx, miny, maxx, maxy = geometry_bounds(border_3857)
        self.px0 = math.floor((minx + ORIGIN) / self.res / TILE) * TILE
        self.py0 = math.floor((ORIGIN - maxy) / self.res / TILE) * TILE
        px1 = math.ceil((maxx + ORIGIN) / self.res / TILE) * TILE
        py1 = math.ceil((ORIGIN - miny) / self.res / TILE) * TILE
        self.width = px1 - self.px0
        self.height = py1 - self.py0
        self.transform = Affine(
            self.res,
            0,
            -ORIGIN + self.px0 * self.res,
            0,
            -self.res,
            ORIGIN - self.py0 * self.res,
        )

    def window(
        self, bounds: tuple[float, float, float, float]
    ) -> tuple[int, int, int, int] | None:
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
    return np.where(
        values == 0, np.nan, MIN_C + (values.astype(np.float32) - 1) * STEP_C
    ).astype(np.float32)


def load_border(path: Path) -> dict:
    """Polygon, MultiPolygon, Feature or FeatureCollection (lon/lat) -> one Polygon or MultiPolygon."""
    data = json.loads(path.read_text())
    if data.get("type") == "FeatureCollection":
        geometries = [feature.get("geometry") for feature in data.get("features", [])]
    elif data.get("type") == "Feature":
        geometries = [data.get("geometry")]
    else:
        geometries = [data]

    polygons = []
    for geometry in geometries:
        kind = geometry.get("type") if isinstance(geometry, dict) else None
        if kind == "Polygon":
            polygons.append(geometry["coordinates"])
        elif kind == "MultiPolygon":
            polygons.extend(geometry["coordinates"])
        else:
            raise ValueError(
                f"border {path}: expected Polygon or MultiPolygon geometries, found {kind or 'no geometry'}"
            )
    if not polygons:
        raise ValueError(f"border {path}: contains no polygons")
    if len(polygons) == 1:
        return {"type": "Polygon", "coordinates": polygons[0]}
    return {"type": "MultiPolygon", "coordinates": polygons}


def geometry_bounds(geometry: dict) -> tuple[float, float, float, float]:
    """(minx, miny, maxx, maxy) over every point of a Polygon or MultiPolygon."""
    polygons = (
        geometry["coordinates"]
        if geometry["type"] == "MultiPolygon"
        else [geometry["coordinates"]]
    )
    points = np.array(
        [point[:2] for polygon in polygons for ring in polygon for point in ring],
        dtype=float,
    )
    minx, miny = points.min(axis=0).tolist()
    maxx, maxy = points.max(axis=0).tolist()
    return minx, miny, maxx, maxy
