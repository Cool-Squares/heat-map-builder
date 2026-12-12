"""The heat-map-builder command line interface."""

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom

from .composite import NoUsableScenes, fill_holes, summer_temperature
from .geotiff import write_geotiff
from .grid import MIN_C, STEP_C, Grid, geometry_bounds, load_border
from .log import log
from .settings import Settings
from .tiles import write_pyramid

FIRST_YEAR = 2013  # Landsat 8
PROCESSING_DAYS = 15
FILL_THRESHOLD = 0.005


def month_day(value: str) -> str:
    try:
        day = datetime.strptime(
            f"2001-{value}", "%Y-%m-%d"
        )  # non-leap year: refuses 02-29
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected MM-DD that exists every year, like 06-01, got {value!r}"
        ) from None
    return day.strftime("%m-%d")


def default_year(from_day: str, to_day: str, today: date) -> int:
    month, day = (int(part) for part in to_day.split("-"))
    year = today.year
    while date(year, month, day) + timedelta(days=PROCESSING_DAYS) > today:
        year -= 1
    return year


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="heat-map-builder",
        description="Build a summer land surface temperature map of any region from Landsat 8/9.",
    )
    parser.add_argument(
        "--border",
        type=Path,
        required=True,
        help="GeoJSON file with the region's outline (lon/lat)",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="output folder; created if missing"
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="summer to map, named by the year it ends in (default: the latest finished summer)",
    )
    parser.add_argument(
        "--from-day",
        type=month_day,
        default="06-01",
        help="MM-DD, start of the summer window",
    )
    parser.add_argument(
        "--to-day",
        type=month_day,
        default="08-31",
        help="MM-DD, end of the summer window; before --from-day means the window crosses New Year (e.g. 12-01 .. 02-28)",
    )
    parser.add_argument(
        "--max-cloud",
        type=float,
        default=80.0,
        help="skip scenes with more cloud cover (percent)",
    )
    parser.add_argument(
        "--balance-passes",
        type=int,
        default=8,
        help="passes that even out weather differences between scenes (0 = off)",
    )
    parser.add_argument(
        "--fill-year",
        type=int,
        default=None,
        help="summer used where the main year has no clear view (default: the year before, 0 = off)",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="scenes downloaded in parallel"
    )
    parser.add_argument(
        "--tiles",
        action="store_true",
        help="also write PNG web-map tiles and manifest.json under OUT/tiles",
    )
    parser.add_argument(
        "--min-zoom", type=int, default=5, help="lowest tile zoom level"
    )
    parser.add_argument(
        "--max-zoom",
        type=int,
        default=11,
        help="highest tile zoom level; also sets the map's resolution (11 ≈ 76 m pixels)",
    )
    args = parser.parse_args(argv)
    if args.year is None:
        args.year = default_year(args.from_day, args.to_day, date.today())
    if args.year < FIRST_YEAR:
        parser.error(f"--year must be {FIRST_YEAR} or later (Landsat 8/9)")
    if args.min_zoom > args.max_zoom:
        parser.error("--min-zoom must not be greater than --max-zoom")
    if args.fill_year is None:
        args.fill_year = args.year - 1 if args.year > FIRST_YEAR else 0
    elif args.fill_year and args.fill_year < FIRST_YEAR:
        parser.error(
            f"--fill-year must be {FIRST_YEAR} or later (Landsat 8/9), or 0 for no fill"
        )
    elif args.fill_year == args.year:
        parser.error("--fill-year must differ from --year")
    return args


def settings_from(args: argparse.Namespace) -> Settings:
    return Settings(
        year=args.year,
        fill_year=args.fill_year,
        from_day=args.from_day,
        to_day=args.to_day,
        max_cloud=args.max_cloud,
        workers=args.workers,
        balance_passes=args.balance_passes,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = settings_from(args)
    start, end = settings.window(args.year)
    try:
        geometry = load_border(args.border)
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot use the border: {error}")
    border_3857 = transform_geom("EPSG:4326", "EPSG:3857", geometry)
    bbox = list(geometry_bounds(geometry))

    grid = Grid(border_3857, args.max_zoom)
    inside = ~geometry_mask(
        [border_3857],
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        all_touched=True,
    )
    log(
        f"Grid z{args.max_zoom}: {grid.width} x {grid.height} px ({grid.res:.1f} m mercator)"
    )

    try:
        celsius, used = summer_temperature(args.year, settings, grid, inside, bbox)
    except NoUsableScenes as error:
        sys.exit(str(error))
    holes = inside & np.isnan(celsius)
    filled = 0
    if args.fill_year and holes.sum() > FILL_THRESHOLD * inside.sum():
        log(
            f"{holes.sum() / inside.sum() * 100:.1f} % of the region has no clear view in {args.year}, filling from {args.fill_year}"
        )
        filled = fill_holes(celsius, holes, settings, grid, inside, bbox)
    valid = celsius[~np.isnan(celsius)]
    p5, p50, p95 = np.percentile(valid, [5, 50, 95])
    log(
        f"Median surface temperature: p5 {p5:.1f} °C, p50 {p50:.1f} °C, p95 {p95:.1f} °C"
    )

    args.out.mkdir(parents=True, exist_ok=True)
    fill_year = args.fill_year if filled else None
    geotiff = args.out / f"{args.border.stem}-heat-{args.year}.tif"
    tags = {
        "year": str(args.year),
        "from": start,
        "to": end,
        "scenes": str(used),
        "fill_year": str(fill_year or ""),
    }
    write_geotiff(geotiff, celsius, grid, tags)
    log(f"Wrote {geotiff}")

    if args.tiles:
        tiles_dir = args.out / "tiles"
        tiles, total = write_pyramid(
            celsius, grid, tiles_dir / str(args.year), args.min_zoom, args.max_zoom
        )
        log(
            f"Total {sum(len(t) for t in tiles.values())} tiles, {total / 1e6:.1f} MB in {tiles_dir / str(args.year)}"
        )
        manifest = {
            "year": args.year,
            "from": start,
            "to": end,
            "scenes": used,
            "fillYear": fill_year,
            "minZoom": args.min_zoom,
            "maxZoom": args.max_zoom,
            "minC": MIN_C,
            "stepC": STEP_C,
            "bounds": [[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
            "tiles": tiles,
        }
        manifest_path = tiles_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
        log(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
