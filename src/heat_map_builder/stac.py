"""Find Landsat scenes on Microsoft Planetary Computer and sign their download URLs."""

import json
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime

STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"


def is_temporary(error: OSError) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code == 429 or error.code >= 500
    return True


def http_json(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "heat-map-builder"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except OSError as error:
            if attempt == 4 or not is_temporary(error):
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


class Token:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.value = ""
        self.expiry = datetime.min.replace(tzinfo=UTC)

    def get(self) -> str:
        with self.lock:
            if (self.expiry - datetime.now(UTC)).total_seconds() < 600:
                answer = http_json(TOKEN_URL)
                self.value = answer["token"]
                self.expiry = datetime.fromisoformat(answer["msft:expiry"])
            return self.value


def search_scenes(
    bbox: list[float], start: str, end: str, max_cloud: float
) -> list[dict]:
    body = {
        "collections": ["landsat-c2-l2"],
        "bbox": bbox,
        "datetime": f"{start}/{end}",
        "query": {
            "eo:cloud_cover": {"lt": max_cloud},
            "platform": {"in": ["landsat-8", "landsat-9"]},
        },
        "limit": 500,
    }
    features: list[dict] = []
    url = STAC_SEARCH
    while url:
        page = http_json(url, body)
        features.extend(page["features"])
        nxt = next(
            (link for link in page.get("links", []) if link.get("rel") == "next"), None
        )
        url, body = (nxt["href"], nxt.get("body", body)) if nxt else (None, body)
    return features
