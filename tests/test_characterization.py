"""Pin the behaviour of the original CoolSquares script."""

import numpy as np
from PIL import Image

SQUARE_3857 = {
    "type": "Polygon",
    "coordinates": [[[1_500_000, 6_400_000], [1_600_000, 6_400_000], [1_600_000, 6_500_000], [1_500_000, 6_500_000], [1_500_000, 6_400_000]]],
}
GRID_Z11 = (281600, 176896, 1536, 1536, (76.43702828517625, 0.0, 1487158.8223163895, 0.0, -76.43702828517625, 6516103.787254706, 0.0, 0.0, 1.0))


def test_encode_decode_golden(mod):
    encoded = mod.encode(np.array([np.nan, -3, 0, 0.1, 20.13, 63.5, 100], dtype=np.float32))
    np.testing.assert_array_equal(encoded, np.array([0, 1, 1, 1, 82, 255, 255], dtype=np.uint8))
    decoded = mod.decode(np.array([0, 1, 82, 255], dtype=np.uint8))
    np.testing.assert_array_equal(decoded, np.array([np.nan, 0.0, 20.25, 63.5], dtype=np.float32))


def test_grid_golden(mod):
    grid = mod.Grid(SQUARE_3857, 11)
    assert (grid.px0, grid.py0, grid.width, grid.height, tuple(grid.transform)) == GRID_Z11


def stack_scenes(mod, scenes: list[tuple[int, int, np.ndarray]], shape: tuple[int, int]):
    """Stack encoded scenes into per-pixel layers exactly like summer_temperature does."""
    count = np.zeros(shape, dtype=np.uint8)
    value_layers: list[np.ndarray] = []
    id_layers: list[np.ndarray] = []
    for used, (row0, col0, values) in enumerate(scenes):
        valid = values > 0
        rows, cols = slice(row0, row0 + values.shape[0]), slice(col0, col0 + values.shape[1])
        counts = count[rows, cols]
        needed = int(counts[valid].max()) + 1
        while len(value_layers) < needed:
            value_layers.append(np.zeros(shape, dtype=np.uint8))
            id_layers.append(np.zeros(shape, dtype=np.uint8))
        for k in range(needed):
            selected = valid & (counts == k)
            value_layers[k][rows, cols][selected] = values[selected]
            id_layers[k][rows, cols][selected] = used
        counts[valid] += 1
    return value_layers, id_layers, count


def test_balanced_median_golden(mod, golden):
    rng = np.random.default_rng(0)
    shape = (128, 128)
    base = 20 + rng.normal(0, 3, shape).astype(np.float32)
    scenes = []
    for (row0, col0), offset in zip([(0, 0), (38, 0), (0, 38), (38, 38)], [0, 2, -1, 3]):
        celsius = base[row0:row0 + 90, col0:col0 + 90] + offset + rng.normal(0, 0.3, (90, 90)).astype(np.float32)
        celsius[rng.random((90, 90)) < 0.05] = np.nan
        scenes.append((row0, col0, mod.encode(celsius)))
    values, ids, count = stack_scenes(mod, scenes, shape)
    result = mod.balanced_median(values, ids, count, len(scenes), 8)
    golden.array("balanced_median", result)


def field(rng: np.random.Generator) -> np.ndarray:
    values = (25 + rng.normal(0, 5, (300, 520))).astype(np.float32)
    values[:40, :60] = np.nan
    return values


def test_halve_golden(mod, golden):
    smaller, px0, py0 = mod.halve(field(np.random.default_rng(1)), 1001, 2000)
    assert (px0, py0) == (500, 1000)
    golden.array("halve", smaller)


def test_write_tiles_golden(mod, golden, tmp_path):
    written, total = mod.write_tiles(field(np.random.default_rng(1)), 1001, 2000, 11, tmp_path)
    expected_dir = golden.tree("tiles", tmp_path)
    expected = sorted(p.relative_to(expected_dir).as_posix() for p in expected_dir.rglob("*.png"))
    assert sorted(f"11/{name}.png" for name in written) == expected
    assert total > 0
    for name in expected:
        with Image.open(expected_dir / name) as want, Image.open(tmp_path / name) as got:
            assert got.mode == "L" and got.info.get("transparency") == 0
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
