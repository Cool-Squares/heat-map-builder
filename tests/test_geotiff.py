"""The summer map is saved as a GeoTIFF in °C."""

import numpy as np
import rasterio

from heat_map_builder.geotiff import write_geotiff
from heat_map_builder.grid import Grid

SQUARE_3857 = {
    "type": "Polygon",
    "coordinates": [
        [
            [1_500_000, 6_400_000],
            [1_520_000, 6_400_000],
            [1_520_000, 6_420_000],
            [1_500_000, 6_420_000],
            [1_500_000, 6_400_000],
        ]
    ],
}


def test_geotiff_round_trip(tmp_path):
    grid = Grid(SQUARE_3857, 11)
    rng = np.random.default_rng(0)
    celsius = rng.uniform(10, 45, (grid.height, grid.width)).astype(np.float32)
    celsius[:20, :30] = np.nan
    path = tmp_path / "border-heat-2025.tif"

    write_geotiff(path, celsius, grid, {"year": "2025", "scenes": "12"})

    with rasterio.open(path) as src:
        assert src.count == 1
        assert src.dtypes == ("float32",)
        assert src.crs == "EPSG:3857"
        assert src.transform == grid.transform
        assert np.isnan(src.nodata)
        assert src.profile["compress"].lower() == "deflate"
        assert src.profile["tiled"]
        np.testing.assert_array_equal(src.read(1), celsius)
        assert src.tags()["year"] == "2025"
        assert src.tags()["scenes"] == "12"
