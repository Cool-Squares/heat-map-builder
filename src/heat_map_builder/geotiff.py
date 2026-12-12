"""Save the summer temperature map as a GeoTIFF in °C."""

from pathlib import Path

import numpy as np
import rasterio

from .grid import Grid


def write_geotiff(
    path: Path, celsius: np.ndarray, grid: Grid, tags: dict[str, str]
) -> None:
    with rasterio.open(
        path,
        mode="w",
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=1,
        dtype="float32",
        crs="EPSG:3857",
        transform=grid.transform,
        nodata=np.nan,
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(celsius, 1)
        dst.update_tags(**tags)
