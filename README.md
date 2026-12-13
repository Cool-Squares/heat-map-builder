# heat-map-builder CLI

Build a map of how hot the ground gets in summer, for any region, from free Landsat 8/9 data. This is the tool
CoolSquares uses for its heat map of Czechia.

It maps land **surface temperature** (ground, roofs, roads at about 10:30 local time), not air temperature.

## Quick start

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run heat-map-builder --border examples/prague.geojson --out out/ --year 2025
```

The border is any GeoJSON Polygon, MultiPolygon, Feature or FeatureCollection in lon/lat (can be drawn on
[geojson.io](https://geojson.io)). See `heat-map-builder --help` for all options.

The summer window defaults to `06-01`..`08-31`. A window like `--from-day 12-01 --to-day 02-28` crosses New
Year; `--year` is always the year the window ends in.

## Output

- `BORDER-heat-YEAR.tif`, where `BORDER` is the border file's name without its extension (the example
  above writes `out/prague-heat-2025.tif`): median summer surface temperature in °C, float32, EPSG:3857, NaN where there is no data.
- With `--tiles`: `tiles/YEAR/{z}/{x}/{y}.png` and `tiles/manifest.json`. Tile pixels are one byte:
  `0` = no data, otherwise `minC + (value − 1) × stepC` °C (0..63.5 °C in 0.25 °C steps).

## Limits

- Memory grows with area and observations per pixel: Czechia at zoom 11 needs about 4–5 GB. Lower `--max-zoom` for larger regions.
- Years from 2013 on; at most 255 scenes per summer; no regions crossing the 180° meridian.

## Licenses

Landsat data courtesy of the U.S. Geological Survey. Apache License 2.0, © 2026 CoolSquares.
