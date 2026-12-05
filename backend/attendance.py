"""Attendance API.

POST /attendance/mark-fixed - same, but only from inside the allowed area
POST /attendance/mark  - photo + GPS -> match the face to a registered student and
                         save an attendance record. The photo is NOT stored.
GET  /attendance       - list records (optionally for one date)
GET/PUT /attendance/geofence - the allowed area (PUT = staff only)
"""
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from pymongo import ASCENDING
from pymongo.errors import DuplicateKeyError, PyMongoError

import face_engine
import geofence
from students import STUDENT, backfill_embeddings, get_collection, public

router = APIRouter(prefix="/attendance", tags=["attendance"])

MIN_MARGIN = 0.05  # best match must beat the runner-up by this much
IST = timezone(timedelta(hours=5, minutes=30))  # attendance "day" follows IST
_indexed = False


def _login(authorization: Optional[str] = Header(None)) -> dict:
    # imported lazily: auth.py imports this module, so a top-level import would be circular
    from auth import current_user

    return current_user(authorization)


def _staff(authorization: Optional[str] = Header(None)) -> dict:
    from auth import require_staff

    return require_staff(_login(authorization))


def _geofence_cfg() -> dict:
    try:
        return geofence.load_config(get_collection().database)
    except PyMongoError:
        return geofence.load_config(None)


class LatLng(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lng: float = Field(..., ge=-180, le=180)


class GeofenceIn(BaseModel):
    enabled: bool = True
    polygon: list[LatLng] = Field(..., min_length=3, max_length=50)
    bufferM: float = Field(10.0, ge=0, le=500)
    maxAccuracyM: float = Field(50.0, ge=5, le=500)
    accuracyBonusCapM: float = Field(20.0, ge=0, le=100)


def get_attendance_collection():
    global _indexed
    col = get_collection().database["attendance"]
    if not _indexed:
        # one record per student per day
        col.create_index([("rollNumber", ASCENDING), ("date", ASCENDING)], unique=True)
        _indexed = True
    return col


def _ist_iso(dt: datetime) -> str:
    if dt.tzinfo is None:  # pymongo returns naive UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST).isoformat(timespec="seconds")


def _record(d: dict) -> dict:
    return {
        "rollNumber": d["rollNumber"],
        "name": d["name"],
        "technology": d["technology"],
        "branch": d["branch"],
        "date": d["date"],
        "markedAt": _ist_iso(d["markedAt"]),
        "latitude": d["latitude"],
        "longitude": d["longitude"],
        "accuracy": d.get("accuracy"),
    }


@router.post("/mark")
def mark_attendance(
    file: UploadFile = File(...),
    latitude: float = Form(..., ge=-90, le=90),
    longitude: float = Form(..., ge=-180, le=180),
    accuracy: Optional[float] = Form(None),
    threshold: float = Query(0.45, ge=0.1, le=0.9, description="Min cosine similarity"),
    user: dict = Depends(_login),
):
    data = file.file.read()
    try:
        bgr = face_engine.decode_image(data)
        faces = face_engine.detect_faces(bgr)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    except Exception:
        raise HTTPException(400, "Invalid image file")

    if len(faces) == 0:
        raise HTTPException(422, "No face found. Look straight at the camera.")

    # only the largest (closest) face marks attendance
    face = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
    if float(face[2]) < face_engine.MIN_FACE_PX_SCAN:
        raise HTTPException(422, "Face is too far away. Move closer to the camera.")
    query = face_engine.embed(bgr, face)

    try:
        students = get_collection()
        backfill_embeddings(students)
        docs = list(
            students.find(
                {**STUDENT, "embedding": {"$exists": True, "$ne": None}},
                {"photo": 0, "passwordHash": 0},
            )
        )
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")

    if not docs:
        raise HTTPException(404, "No registered students with a face photo")

    mat = np.array([d["embedding"] for d in docs], dtype=np.float32)
    scores = mat @ query
    bi = int(np.argmax(scores))
    best = float(scores[bi])
    second = float(np.partition(scores, -2)[-2]) if len(scores) > 1 else -1.0
    if best < threshold:
        print(f"[attendance] unknown face best={best:.3f}")
        raise HTTPException(404, "Face not recognised. Please try again.")
    if best - second < MIN_MARGIN:
        # two people look almost equally likely: do not guess, never mark the wrong one
        print(f"[attendance] ambiguous best={best:.3f} ({docs[bi]['rollNumber']}) second={second:.3f}")
        raise HTTPException(404, "Could not identify you clearly. Try again facing the camera in good light.")

    student = docs[bi]
    # a student can only mark their OWN attendance (no marking for a friend)
    if user["role"] == "student" and student["rollNumber"] != user.get("rollNumber"):
        print(f"[attendance] blocked: {user.get('rollNumber')} matched as {student['rollNumber']}")
        raise HTTPException(403, "This face does not match your account.")
    now = datetime.now(timezone.utc)
    record = {
        "rollNumber": student["rollNumber"],
        "name": student["name"],
        "technology": student["technology"],
        "branch": student["branch"],
        "date": now.astimezone(IST).strftime("%Y-%m-%d"),
        "markedAt": now,
        "latitude": latitude,
        "longitude": longitude,
        "accuracy": accuracy,
        "score": round(best, 4),
    }

    already = False
    try:
        col = get_attendance_collection()
        try:
            col.insert_one(record)
        except DuplicateKeyError:
            already = True
            record = col.find_one(
                {"rollNumber": record["rollNumber"], "date": record["date"]}
            )
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")

    print(f"[attendance] {student['rollNumber']} score={best:.3f} already={already}")
    return {
        "message": "Already marked today" if already else "Attendance marked",
        "alreadyMarked": already,
        "score": round(best, 4),
        "student": public(student),
        "attendance": _record(record),
    }


@router.post("/mark-fixed")
def mark_attendance_fixed(
    file: UploadFile = File(...),
    latitude: float = Form(..., ge=-90, le=90),
    longitude: float = Form(..., ge=-180, le=180),
    accuracy: Optional[float] = Form(None),
    mocked: bool = Form(False),
    threshold: float = Query(0.45, ge=0.1, le=0.9, description="Min cosine similarity"),
    user: dict = Depends(_login),
):
    """Fixed Location Attendance: same face matching as /attendance/mark, but only
    accepted from inside the allowed area (see geofence.py)."""
    cfg = _geofence_cfg()
    if cfg.get("enabled", True):
        if mocked:
            raise HTTPException(403, "Fake / mock location detected. Turn it off and try again.")
        ok, msg, _dist = geofence.check(latitude, longitude, accuracy, cfg)
        if not ok:
            print(f"[attendance] fixed-location blocked: {user.get('rollNumber')} {msg}")
            raise HTTPException(403, msg)
    # inside the area: reuse the existing marking logic unchanged
    return mark_attendance(
        file=file,
        latitude=latitude,
        longitude=longitude,
        accuracy=accuracy,
        threshold=threshold,
        user=user,
    )


@router.get("/geofence")
def get_geofence(_: dict = Depends(_login)):
    """The allowed area, so the app can warn before the camera opens."""
    return _geofence_cfg()


@router.put("/geofence")
def set_geofence(body: GeofenceIn, _: dict = Depends(_staff)):
    """Staff: replace the allowed area (corner points of the building)."""
    cfg = body.model_dump()
    try:
        geofence.save_config(get_collection().database, cfg)
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    return cfg


@router.get("")
def list_attendance(
    date: Optional[str] = Query(None, description="YYYY-MM-DD (IST)"),
    month: Optional[str] = Query(None, description="YYYY-MM (IST)"),
    roll: Optional[str] = Query(None),
    user: dict = Depends(_login),
):
    query = {}
    if date:
        query["date"] = date
    elif month:
        if not re.fullmatch(r"\d{4}-\d{2}", month):
            raise HTTPException(422, "month must be YYYY-MM")
        query["date"] = {"$regex": f"^{month}-"}
    if user["role"] == "student":
        # students only ever see their own records, whatever `roll` says
        query["rollNumber"] = user.get("rollNumber") or "__none__"
    elif roll:
        query["rollNumber"] = roll.strip().upper()
    try:
        docs = get_attendance_collection().find(query).sort("markedAt", -1).limit(5000 if month else 500)
        return [_record(d) for d in docs]
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
