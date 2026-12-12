"""Borders can be any polygon-shaped GeoJSON: Polygon, MultiPolygon, Feature or FeatureCollection."""

import json

import numpy as np
import pytest
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom

from heat_map_builder.grid import Grid, geometry_bounds, load_border


def box(x0, y0, x1, y1):
    """Coordinates of a rectangular Polygon (one outer ring, closed)."""
    return [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]


PART_A = box(0, 0, 1, 1)
PART_B = box(3, 2, 4, 5)
MULTI = {"type": "MultiPolygon", "coordinates": [PART_A, PART_B]}


def feature(geometry):
    return {"type": "Feature", "properties": {}, "geometry": geometry}


def write(tmp_path, data):
    path = tmp_path / "border.geojson"
    path.write_text(json.dumps(data))
    return path


def test_polygon_file(tmp_path):
    assert (
        load_border(write(tmp_path, {"type": "Polygon", "coordinates": PART_A}))["type"]
        == "Polygon"
    )


def test_feature_file(tmp_path):
    assert (
        load_border(
            write(tmp_path, feature({"type": "Polygon", "coordinates": PART_A}))
        )["type"]
        == "Polygon"
    )


def test_featurecollection_single(tmp_path):
    collection = {
        "type": "FeatureCollection",
        "features": [feature({"type": "Polygon", "coordinates": PART_A})],
    }
    assert load_border(write(tmp_path, collection))["type"] == "Polygon"


def test_featurecollection_many_becomes_multipolygon(tmp_path):
    collection = {
        "type": "FeatureCollection",
        "features": [
            feature({"type": "Polygon", "coordinates": PART_A}),
            feature({"type": "Polygon", "coordinates": PART_B}),
        ],
    }
    geometry = load_border(write(tmp_path, collection))
    assert geometry["type"] == "MultiPolygon"
    assert len(geometry["coordinates"]) == 2


def test_multipolygon_file(tmp_path):
    assert load_border(write(tmp_path, MULTI)) == MULTI


def test_multipolygon_bounds():
    assert geometry_bounds(MULTI) == (0, 0, 4, 5)


def test_polygon_bounds():
    assert geometry_bounds({"type": "Polygon", "coordinates": PART_B}) == (3, 2, 4, 5)


def pixel(grid, lon, lat):
    x, y = transform_geom(
        "EPSG:4326", "EPSG:3857", {"type": "Point", "coordinates": [lon, lat]}
    )["coordinates"]
    col, row = ~grid.transform @ (x, y)
    return int(row), int(col)


def test_grid_covers_both_parts():
    border_3857 = transform_geom("EPSG:4326", "EPSG:3857", MULTI)
    grid = Grid(border_3857, 8)
    inside = geometry_mask(
        [border_3857],
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        invert=True,
    )
    assert inside[pixel(grid, 0.5, 0.5)]
    assert inside[pixel(grid, 3.5, 3.5)]
    assert not inside[pixel(grid, 2.0, 2.0)]


@pytest.mark.parametrize(
    "data",
    [
        {"type": "FeatureCollection", "features": []},
        feature(None),
        {"type": "Point", "coordinates": [14.4, 50.1]},
        feature({"type": "LineString", "coordinates": [[0, 0], [1, 1]]}),
    ],
    ids=["empty-collection", "null-geometry", "point", "linestring-feature"],
)
def test_rejects_unusable_borders(tmp_path, data):
    with pytest.raises(ValueError, match="border"):
        load_border(write(tmp_path, data))


def test_cli_accepts_multipolygon_border(tmp_path, monkeypatch):
    """The whole command works with a two-part region (Landsat processing replaced by a flat 25 °C)."""
    from heat_map_builder import cli

    def fake_summer(year, args, grid, inside, bbox):
        assert bbox == [0, 0, 4, 5]
        celsius = np.full((grid.height, grid.width), 25.0, dtype=np.float32)
        celsius[~inside] = np.nan
        return celsius, 1

    monkeypatch.setattr(cli, "summer_temperature", fake_summer)
    monkeypatch.setattr(cli, "write_geotiff", lambda *args: None)
    cli.main(
        [
            "--border",
            str(write(tmp_path, MULTI)),
            "--out",
            str(tmp_path / "out"),
            "--max-zoom",
            "8",
            "--min-zoom",
            "8",
        ]
    )


def test_cli_reports_bad_border_in_one_line(tmp_path):
    from heat_map_builder import cli

    with pytest.raises(SystemExit) as exit_info:
        cli.main(
            [
                "--border",
                str(write(tmp_path, {"type": "Point", "coordinates": [14.4, 50.1]})),
                "--out",
                str(tmp_path / "out"),
            ]
        )
    assert "border" in str(exit_info.value.code) and "Point" in str(
        exit_info.value.code
    )
