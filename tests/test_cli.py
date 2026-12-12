import json

import numpy as np
import pytest

from heat_map_builder import cli
from heat_map_builder.grid import Grid
from heat_map_builder.tiles import write_pyramid

REQUIRED = ["--border", "b.geojson", "--out", "o"]


def test_defaults():
    args = cli.parse_args(REQUIRED)
    assert (args.from_day, args.to_day) == ("06-01", "08-31")
    assert args.max_cloud == 80.0
    assert args.balance_passes == 8
    assert args.fill_year == args.year - 1
    assert args.workers == 4
    assert args.tiles is False
    assert (args.min_zoom, args.max_zoom) == (5, 11)


@pytest.mark.parametrize("argv", [["--border", "b.geojson"], ["--out", "o"]])
def test_border_and_out_required(argv):
    with pytest.raises(SystemExit):
        cli.parse_args(argv)


def test_year_before_2013_rejected():
    with pytest.raises(SystemExit):
        cli.parse_args([*REQUIRED, "--year", "2012"])


@pytest.mark.parametrize(
    "option, value", [("--from-day", "6/1"), ("--to-day", "13-40")]
)
def test_bad_day_rejected(option, value):
    with pytest.raises(SystemExit):
        cli.parse_args([*REQUIRED, option, value])


def test_min_zoom_above_max_rejected():
    with pytest.raises(SystemExit):
        cli.parse_args([*REQUIRED, "--min-zoom", "9", "--max-zoom", "8"])


def test_fill_year_zero_disables():
    assert cli.parse_args([*REQUIRED, "--fill-year", "0"]).fill_year == 0


def warm_field(grid: Grid) -> np.ndarray:
    return np.full((grid.height, grid.width), 25.0, dtype=np.float32)


def test_pyramid_leaves_siblings_alone(tmp_path, square_3857):
    keep = tmp_path / "tiles" / "2020" / "keep.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("older year")
    grid = Grid(square_3857, 11)
    write_pyramid(warm_field(grid), grid, tmp_path / "tiles" / "2024", 10, 11)
    assert keep.exists()
    assert (tmp_path / "tiles" / "2024" / "11").is_dir()


def test_pyramid_replaces_its_own_stale_tiles(tmp_path, square_3857):
    stale = tmp_path / "2024" / "3" / "0" / "0.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    grid = Grid(square_3857, 11)
    tiles, total = write_pyramid(warm_field(grid), grid, tmp_path / "2024", 10, 11)
    assert not stale.exists()
    assert sorted(tiles) == ["10", "11"] and all(tiles.values()) and total > 0


@pytest.fixture
def offline_run(border_file, monkeypatch):
    """Run main() with Landsat processing replaced by a uniform 25 °C summer, recording GeoTIFF writes."""
    written = []

    def fake_summer(year, args, grid, inside, bbox):
        celsius = warm_field(grid)
        celsius[~inside] = np.nan
        return celsius, 3

    monkeypatch.setattr(cli, "summer_temperature", fake_summer)
    monkeypatch.setattr(
        cli,
        "write_geotiff",
        lambda path, celsius, grid, tags: written.append((path, tags)),
    )

    def run(*extra: str):
        cli.main(["--border", str(border_file), "--year", "2025", *extra])
        return written

    return run


def test_main_creates_missing_out_dir(offline_run, tmp_path, capsys):
    out = tmp_path / "a" / "b"
    written = offline_run("--out", str(out))
    assert out.is_dir()
    assert [path for path, _ in written] == [out / "border-heat-2025.tif"]
    assert written[0][1]["year"] == "2025" and written[0][1]["scenes"] == "3"
    assert not (out / "tiles").exists()
    assert "Czechia" not in capsys.readouterr().err


def test_main_tiles_and_manifest(offline_run, tmp_path):
    out = tmp_path / "out"
    offline_run("--out", str(out), "--tiles", "--min-zoom", "9", "--max-zoom", "11")
    manifest = json.loads((out / "tiles" / "manifest.json").read_text())
    assert (manifest["minZoom"], manifest["maxZoom"], manifest["year"]) == (9, 11, 2025)
    assert sorted(manifest["tiles"]) == ["10", "11", "9"]
    tile = manifest["tiles"]["11"][0]
    assert (out / "tiles" / "2025" / "11" / f"{tile}.png").is_file()


def test_all_scenes_failing_gives_clear_error(tmp_path, border_file, monkeypatch):
    """If every download fails (e.g. the catalog is down), the run stops with a readable message, not a numpy error."""
    from heat_map_builder import composite

    fake_scene = {
        "id": "LC09_TEST",
        "properties": {"datetime": "2025-07-01T10:00:00Z", "eo:cloud_cover": 5.0},
    }
    monkeypatch.setattr(
        composite, "search_scenes", lambda *args: [fake_scene, fake_scene]
    )
    monkeypatch.setattr(composite, "read_scene", lambda *args: None)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(
            [
                "--border",
                str(border_file),
                "--out",
                str(tmp_path / "out"),
                "--year",
                "2025",
                "--fill-year",
                "0",
            ]
        )
    assert "No usable" in str(exit_info.value.code)


def test_window_within_one_year():
    args = cli.parse_args([*REQUIRED, "--year", "2025"])
    assert cli.settings_from(args).window(2025) == ("2025-06-01", "2025-08-31")


def test_window_crossing_new_year_ends_in_the_given_year():
    """A southern-hemisphere summer: --year names the year the summer ends in."""
    args = cli.parse_args(
        [*REQUIRED, "--year", "2025", "--from-day", "12-01", "--to-day", "02-28"]
    )
    assert cli.settings_from(args).window(2025) == ("2024-12-01", "2025-02-28")


def test_day_is_zero_padded():
    assert cli.parse_args([*REQUIRED, "--from-day", "6-1"]).from_day == "06-01"


def test_leap_day_rejected():
    with pytest.raises(SystemExit):
        cli.parse_args([*REQUIRED, "--to-day", "02-29"])


@pytest.mark.parametrize(
    "today, from_day, to_day, expected",
    [
        ("2026-09-14", "06-01", "08-31", 2025),
        ("2026-09-15", "06-01", "08-31", 2026),
        ("2026-03-14", "12-01", "02-28", 2025),
        ("2026-03-15", "12-01", "02-28", 2026),
    ],
)
def test_default_year_is_latest_finished_summer(today, from_day, to_day, expected):
    from datetime import date

    assert cli.default_year(from_day, to_day, date.fromisoformat(today)) == expected


def test_fill_year_default_off_for_first_landsat_year():
    assert cli.parse_args([*REQUIRED, "--year", str(cli.FIRST_YEAR)]).fill_year == 0


@pytest.mark.parametrize("fill_year", ["2010", "2025"])
def test_bad_fill_year_rejected(fill_year):
    with pytest.raises(SystemExit):
        cli.parse_args([*REQUIRED, "--year", "2025", "--fill-year", fill_year])
