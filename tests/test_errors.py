"""Temporary failures are retried; permanent ones and programming errors surface right away."""

import io
import urllib.error

import numpy as np
import pytest

from heat_map_builder import composite, scene, stac
from heat_map_builder.composite import NoUsableScenes, fill_holes
from heat_map_builder.settings import Settings

SETTINGS = Settings(year=2025, fill_year=2024, from_day="06-01", to_day="08-31")


def http_error(code):
    return urllib.error.HTTPError(
        "https://example.test", code, "error", {}, io.BytesIO()
    )


@pytest.fixture
def no_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(stac.time, "sleep", sleeps.append)
    monkeypatch.setattr(scene.time, "sleep", sleeps.append)
    return sleeps


def failing_urlopen(error, calls):
    def urlopen(*args, **kwargs):
        calls.append(1)
        raise error

    return urlopen


def test_http_client_error_is_not_retried(monkeypatch, no_sleep):
    calls = []
    monkeypatch.setattr(
        stac.urllib.request, "urlopen", failing_urlopen(http_error(400), calls)
    )
    with pytest.raises(urllib.error.HTTPError):
        stac.http_json("https://example.test")
    assert len(calls) == 1 and no_sleep == []


@pytest.mark.parametrize(
    "error",
    [http_error(503), http_error(429), urllib.error.URLError("down"), TimeoutError()],
)
def test_temporary_http_failures_are_retried(monkeypatch, no_sleep, error):
    calls = []
    monkeypatch.setattr(stac.urllib.request, "urlopen", failing_urlopen(error, calls))
    with pytest.raises(OSError):
        stac.http_json("https://example.test")
    assert len(calls) == 5


class FakeToken:
    def get(self):
        return "sas"


def test_scene_with_missing_asset_is_skipped_without_retrying(no_sleep):
    item = {"id": "LC09_BROKEN", "assets": {}, "properties": {}}
    assert scene.read_scene(item, FakeToken(), None, None) is None
    assert no_sleep == []


def test_scene_read_error_is_retried(monkeypatch, no_sleep):
    opened = []

    def broken_open(*args, **kwargs):
        opened.append(1)
        raise OSError("connection reset")

    monkeypatch.setattr(scene.rasterio, "open", broken_open)
    item = {
        "id": "LC09_FLAKY",
        "assets": {"lwir11": {"href": "https://example.test/b10.tif"}},
        "properties": {},
    }
    assert scene.read_scene(item, FakeToken(), None, None) is None
    assert len(opened) == 3


@pytest.mark.parametrize(
    "error", [NoUsableScenes("none"), urllib.error.URLError("down")]
)
def test_fill_skipped_when_fill_year_unavailable(monkeypatch, error):
    def unavailable(*args):
        raise error

    monkeypatch.setattr(composite, "summer_temperature", unavailable)
    celsius = np.array([[20.0, np.nan]], dtype=np.float32)
    holes = np.isnan(celsius)
    assert (
        fill_holes(celsius, holes, SETTINGS, None, np.ones_like(holes), [0, 0, 1, 1])
        == 0
    )


def test_fill_does_not_hide_bugs(monkeypatch):
    def buggy(*args):
        raise KeyError("datetime")

    monkeypatch.setattr(composite, "summer_temperature", buggy)
    celsius = np.array([[20.0, np.nan]], dtype=np.float32)
    holes = np.isnan(celsius)
    with pytest.raises(KeyError):
        fill_holes(celsius, holes, SETTINGS, None, np.ones_like(holes), [0, 0, 1, 1])
