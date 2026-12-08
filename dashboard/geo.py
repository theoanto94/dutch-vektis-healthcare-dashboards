"""Municipality polygons and official names (no database needed)."""

import json
import urllib.request
from pathlib import Path
from typing import Optional

GEOJSON_PATH = Path(__file__).resolve().parent.parent / "data" / "gemeente_2023.geojson"
GEOJSON_URL  = "https://cartomap.github.io/nl/wgs84/gemeente_2023.geojson"
GEOJSON_KEY  = "properties.statcode"  # cartomap encodes GM#### as `statcode`


def _load_geojson() -> Optional[dict]:
    """Load cartomap municipality polygons; download on first run."""
    if not GEOJSON_PATH.exists():
        try:
            print(f"Downloading municipality GeoJSON from {GEOJSON_URL}...")
            GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(GEOJSON_URL, GEOJSON_PATH)
        except Exception as exc:
            print(f"  WARNING: could not download GeoJSON ({exc}); choropleth will be disabled.")
            return None
    try:
        return json.loads(GEOJSON_PATH.read_text())
    except Exception as exc:
        print(f"  WARNING: could not parse GeoJSON ({exc}); choropleth will be disabled.")
        return None


GEOJSON = _load_geojson()

# Official CBS name per GM#### code. The postcode lookup mixes forms such as
# "Gemeente Voorst" and "Ommen Municipality"; only the display is replaced.
OFFICIAL_NAMES = {} if GEOJSON is None else {
    ft["properties"]["statcode"]: ft["properties"]["statnaam"] for ft in GEOJSON["features"]}
