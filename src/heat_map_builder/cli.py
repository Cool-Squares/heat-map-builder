"""The heat-map-builder command line."""

import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom

from .composite import NoUsableScenes, fill_holes, summer_temperature
from .grid import MIN_C, STEP_C, Grid
from .log import log
from .tiles import halve, write_tiles


MAX_ZOOM = 11
MIN_ZOOM = 5
ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    today = date.today()
    default_year = today.year if today >= date(today.year, 9, 15) else today.year - 1
    parser = argparse.ArgumentParser(description="Build summer land surface temperature tiles for Czechia from Landsat 8/9.")
    parser.add_argument("--year", type=int, default=default_year)
    parser.add_argument("--from-day", default="06-01", help="MM-DD, start of the summer window")
    parser.add_argument("--to-day", default="08-31", help="MM-DD, end of the summer window")
    parser.add_argument("--max-cloud", type=float, default=80.0, help="skip scenes with more cloud cover (percent)")
    parser.add_argument("--balance-passes", type=int, default=8, help="passes that even out weather differences between scenes (0 = off)")
    parser.add_argument("--fill-year", type=int, default=None, help="summer used where the main year has no clear view (default: the year before, 0 = off)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--border", type=Path, default=ROOT / "public" / "cz-border.geojson")
    parser.add_argument("--out", type=Path, default=ROOT / "public" / "heat")
    parser.add_argument("--manifest", type=Path, default=ROOT / "components" / "map" / "heatData.json")
    args = parser.parse_args()
    if args.fill_year is None:
        args.fill_year = args.year - 1

    start, end = f"{args.year}-{args.from_day}", f"{args.year}-{args.to_day}"
    border = json.loads(args.border.read_text())
    geometry = border["features"][0]["geometry"] if "features" in border else border["geometry"]
    border_3857 = transform_geom("EPSG:4326", "EPSG:3857", geometry)
    lon_lat = np.array([pt for ring in geometry["coordinates"] for pt in ring])
    bbox = [*lon_lat.min(axis=0).tolist(), *lon_lat.max(axis=0).tolist()]

    grid = Grid(border_3857, MAX_ZOOM)
    inside = ~geometry_mask([border_3857], out_shape=(grid.height, grid.width), transform=grid.transform, all_touched=True)
    log(f"Grid z{MAX_ZOOM}: {grid.width} x {grid.height} px ({grid.res:.1f} m mercator)")

    try:
        celsius, used = summer_temperature(args.year, args, grid, inside, bbox)
    except NoUsableScenes as error:
        sys.exit(str(error))
    holes = inside & np.isnan(celsius)
    filled = 0
    if args.fill_year and holes.sum() > 0.005 * inside.sum():
        log(f"{holes.sum() / inside.sum() * 100:.1f} % of Czechia has no clear view in {args.year}, filling from {args.fill_year}")
        filled = fill_holes(celsius, holes, args, grid, inside, bbox)
    valid = celsius[~np.isnan(celsius)]
    log(f"Median surface temperature: p5 {np.percentile(valid, 5):.1f} °C, p50 {np.percentile(valid, 50):.1f} °C, p95 {np.percentile(valid, 95):.1f} °C")

    out_dir = args.out / str(args.year)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tiles: dict[str, list[str]] = {}
    total = 0
    values, px0, py0 = celsius, grid.px0, grid.py0
    for zoom in range(MAX_ZOOM, MIN_ZOOM - 1, -1):
        if zoom < MAX_ZOOM:
            values, px0, py0 = halve(values, px0, py0)
        written, size = write_tiles(values, px0, py0, zoom, out_dir)
        tiles[str(zoom)] = sorted(written)
        total += size
        log(f"z{zoom}: {len(written)} tiles, {size / 1e6:.1f} MB")
    log(f"Total {sum(len(t) for t in tiles.values())} tiles, {total / 1e6:.1f} MB in {out_dir}")
    for old in args.out.iterdir():
        if old.is_dir() and old.name.isdigit() and old.name != str(args.year):
            shutil.rmtree(old)
            log(f"Removed tiles of {old.name}")

    manifest = {
        "year": args.year,
        "from": start,
        "to": end,
        "scenes": used,
        "fillYear": args.fill_year if filled else None,
        "minZoom": MIN_ZOOM,
        "maxZoom": MAX_ZOOM,
        "minC": MIN_C,
        "stepC": STEP_C,
        "bounds": [[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
        "tiles": tiles,
    }
    args.manifest.write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    log(f"Wrote {args.manifest}")


if __name__ == "__main__":
    main()
