"""Attendance boundary (geofence).

A student may only mark attendance when their GPS position is inside the
allowed polygon (the building outline), plus a small tolerance for GPS error.

The polygon below was traced from the outline you drew on the in-app map and is
an ESTIMATE (about +-3 m). Replace it with exact corner points: in Google Maps right-click each
corner of the building and click the coordinates to copy them. Staff can also
update it at runtime with  PUT /attendance/geofence  (stored in MongoDB, so no
redeploy is needed).
"""
from math import cos, radians, hypot
from typing import List, Optional

from pymongo.errors import PyMongoError

DEFAULT_GEOFENCE = {
    "enabled": True,
    # corners in order around the building (clockwise or anti-clockwise)
    "polygon": [
        {"lat": 17.087832, "lng": 82.068414},  # top-left
        {"lat": 17.087850, "lng": 82.069169},  # top-right
        {"lat": 17.087675, "lng": 82.069169},  # bottom-right
        {"lat": 17.087675, "lng": 82.068429},  # bottom-left
    ],
    # allowed distance OUTSIDE the outline. 0 = strictly inside the green outline
    "bufferM": 0.0,
    # reject a GPS fix that is less accurate than this (metres). The building is
    # only ~19 m deep, so a fix worse than ~30 m cannot prove anyone is inside.
    "maxAccuracyM": 30.0,
    # extra tolerance granted from the fix's own accuracy (0 = none: a weak fix
    # is rejected instead of being given extra room)
    "accuracyBonusCapM": 0.0,
}

_SETTINGS_ID = "attendance_geofence"


def load_config(db=None) -> dict:
    """Saved config from MongoDB, or the default when none / DB unavailable."""
    if db is not None:
        try:
            doc = db["settings"].find_one({"_id": _SETTINGS_ID})
            if doc:
                cfg = {**DEFAULT_GEOFENCE, **{k: v for k, v in doc.items() if k != "_id"}}
                return cfg
        except PyMongoError:
            pass
    return dict(DEFAULT_GEOFENCE)


def save_config(db, cfg: dict) -> None:
    db["settings"].replace_one({"_id": _SETTINGS_ID}, {"_id": _SETTINGS_ID, **cfg}, upsert=True)


def _project(points: List[dict], lat0: float, lon0: float):
    """lat/lng -> local metres (x east, y north) around (lat0, lon0)."""
    kx = 111320.0 * cos(radians(lat0))
    ky = 110574.0
    return [((p["lng"] - lon0) * kx, (p["lat"] - lat0) * ky) for p in points]


def _seg_dist(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return hypot(px - (ax + t * dx), py - (ay + t * dy))


def distance_outside_m(lat: float, lng: float, polygon: List[dict]) -> float:
    """0 when inside the polygon, otherwise metres to the nearest edge."""
    lat0 = sum(p["lat"] for p in polygon) / len(polygon)
    lon0 = sum(p["lng"] for p in polygon) / len(polygon)
    poly = _project(polygon, lat0, lon0)
    (x, y), = _project([{"lat": lat, "lng": lng}], lat0, lon0)

    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    if inside:
        return 0.0
    return min(
        _seg_dist(x, y, *poly[i], *poly[(i + 1) % n]) for i in range(n)
    )


def check(lat: float, lng: float, accuracy: Optional[float], cfg: dict):
    """Returns (ok, message, distance_outside_m)."""
    if not cfg.get("enabled", True):
        return True, "", 0.0
    if accuracy is not None and accuracy > cfg["maxAccuracyM"]:
        return (
            False,
            f"GPS signal is too weak (±{accuracy:.0f} m). Move near a window or "
            "outside and try again.",
            0.0,
        )
    dist = distance_outside_m(lat, lng, cfg["polygon"])
    allowed = cfg["bufferM"] + min(accuracy or 0.0, cfg["accuracyBonusCapM"])
    if dist > allowed:
        return (
            False,
            f"You are outside the attendance area (about {dist:.0f} m away). "
            "Go inside the building and try again.",
            dist,
        )
    return True, "", dist
