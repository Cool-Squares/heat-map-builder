import json
import shutil
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden",
        action="store_true",
        help="rewrite golden files in tests/data from the current code",
    )


@pytest.fixture
def square_3857():
    """A 100 km square in Web Mercator meters, around Prague."""
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [1_500_000, 6_400_000],
                [1_600_000, 6_400_000],
                [1_600_000, 6_500_000],
                [1_500_000, 6_500_000],
                [1_500_000, 6_400_000],
            ]
        ],
    }


@pytest.fixture
def border_file(tmp_path):
    """A GeoJSON border file (lon/lat) of a small box in Prague."""
    path = tmp_path / "border.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "Polygon",
                "coordinates": [
                    [
                        [14.40, 50.05],
                        [14.45, 50.05],
                        [14.45, 50.08],
                        [14.40, 50.08],
                        [14.40, 50.05],
                    ]
                ],
            }
        )
    )
    return path


class Golden:
    def __init__(self, update: bool) -> None:
        self.update = update

    def array(self, name: str, actual: np.ndarray) -> None:
        path = DATA / f"{name}.npy"
        if self.update:
            DATA.mkdir(parents=True, exist_ok=True)
            np.save(path, actual)
        np.testing.assert_array_equal(actual, np.load(path))

    def tree(self, name: str, actual_dir: Path) -> Path:
        """Return the golden copy of a directory, refreshing it from actual_dir when updating."""
        path = DATA / name
        if self.update:
            shutil.rmtree(path, ignore_errors=True)
            shutil.copytree(actual_dir, path)
        return path


@pytest.fixture
def golden(request):
    return Golden(request.config.getoption("--update-golden"))
