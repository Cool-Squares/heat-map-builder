"""Read one Landsat scene: mask clouds, compute surface temperature in °C, reproject it onto the grid."""

import time
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, array_bounds
from rasterio.warp import reproject, transform_bounds

from .grid import Grid, encode
from .log import log
from .stac import Token

QA_REJECT = 0b111111
FALLBACK_EMISSIVITY = 0.97
THERMAL_CONSTANTS = {
    "landsat-8": (774.8853, 1321.0789),
    "landsat-9": (799.0284, 1329.2405),
}
GDAL_OPTIONS: dict[str, Any] = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "VSI_CACHE": "TRUE",
}


def fixed_emissivity_celsius(item: dict, sas: str) -> np.ndarray:
    bands = {}
    for name, scale in (
        ("trad", 0.001),
        ("urad", 0.001),
        ("drad", 0.001),
        ("atran", 0.0001),
    ):
        with rasterio.open(
            f"{item['assets'][name]['href']}?{sas}", overview_level=0
        ) as src:
            data = src.read(1)
        bands[name] = np.where(data == -9999, np.nan, data.astype(np.float32) * scale)
    k1, k2 = THERMAL_CONSTANTS[item["properties"]["platform"]]
    with np.errstate(invalid="ignore", divide="ignore"):
        leaving = (bands["trad"] - bands["urad"]) / bands["atran"]
        blackbody = (
            leaving - (1 - FALLBACK_EMISSIVITY) * bands["drad"]
        ) / FALLBACK_EMISSIVITY
        kelvin = k2 / np.log(k1 / blackbody + 1)
    return np.where(blackbody > 0, kelvin - 273.15, np.nan).astype(np.float32)


def read_scene(item: dict, token: Token, grid: Grid, inside: np.ndarray):
    for attempt in range(3):
        try:
            with rasterio.Env(**GDAL_OPTIONS):
                sas = token.get()
                with rasterio.open(
                    f"{item['assets']['lwir11']['href']}?{sas}", overview_level=0
                ) as src:
                    raw = src.read(1)
                    src_transform, src_crs = src.transform, src.crs
                with rasterio.open(
                    f"{item['assets']['qa_pixel']['href']}?{sas}"
                ) as qa_src:
                    qa = qa_src.read(1)

                height, width = raw.shape
                rejected = np.ones((2 * height, 2 * width), dtype=bool)
                h, w = min(2 * height, qa.shape[0]), min(2 * width, qa.shape[1])
                rejected[:h, :w] = (qa[:h, :w] & QA_REJECT) != 0
                rejected = rejected.reshape(height, 2, width, 2).any(axis=(1, 3))

                celsius = raw.astype(np.float32) * 0.00341802 + 149.0 - 273.15
                celsius[raw == 0] = np.nan
                gap = (raw == 0) & ~rejected
                if gap.any():
                    celsius[gap] = fixed_emissivity_celsius(item, sas)[gap]
                celsius[rejected | (celsius < -5) | (celsius > 70)] = np.nan
                if np.isnan(celsius).all():
                    return None

                bounds = transform_bounds(
                    src_crs, "EPSG:3857", *array_bounds(height, width, src_transform)
                )
                window = grid.window(bounds)
                if window is None:
                    return None
                row0, col0, rows, cols = window
                dst = np.full((rows, cols), np.nan, dtype=np.float32)
                reproject(
                    source=celsius,
                    destination=dst,
                    src_transform=src_transform,
                    src_crs=src_crs,
                    src_nodata=np.nan,
                    dst_transform=grid.transform @ Affine.translation(col0, row0),
                    dst_crs="EPSG:3857",
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                values = encode(dst)
                values[~inside[row0 : row0 + rows, col0 : col0 + cols]] = 0
                return row0, col0, values
        except OSError as error:
            if attempt == 2:
                log(f"  skipped {item['id']}: {error}")
                return None
            time.sleep(5 * (attempt + 1))
        except Exception as error:  # noqa: BLE001 - e.g. a missing asset: retrying won't help
            log(f"  skipped {item['id']}: {type(error).__name__}: {error}")
            return None
    return None
