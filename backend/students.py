import io
import os
from datetime import datetime, timezone

import certifi
from bson import Binary
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps
from pymongo import ASCENDING, MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError

router = APIRouter(prefix="/students", tags=["students"])

_client = None
_indexed = False


def get_collection():
    """Connect lazily so the app still starts if MongoDB is not configured."""
    global _client, _indexed
    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise HTTPException(503, "MONGODB_URI environment variable is not set")
    if _client is None:
        _client = MongoClient(
            uri, serverSelectionTimeoutMS=8000, tlsCAFile=certifi.where()
        )
    col = _client[os.getenv("MONGODB_DB", "college")]["students"]
    if not _indexed:
        col.create_index([("rollNumber", ASCENDING)], unique=True)
        _indexed = True
    return col


def compress_image(data: bytes) -> bytes:
    """Resize to max 500px and re-encode as JPEG (keeps each photo ~30-80 KB)."""
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file")
    img.thumbnail((500, 500))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@router.post("")
def add_student(
    rollNumber: str = Form(...),
    name: str = Form(...),
    technology: str = Form(...),
    branch: str = Form(...),
    photo: UploadFile = File(...),
):
    roll = rollNumber.strip().upper()
    if not (roll and name.strip() and technology.strip() and branch.strip()):
        raise HTTPException(400, "All fields are required")
    if not (photo.content_type or "").startswith("image/"):
        raise HTTPException(400, "Profile pic must be an image")

    image_bytes = compress_image(photo.file.read())
    doc = {
        "rollNumber": roll,
        "name": name.strip(),
        "technology": technology.strip(),
        "branch": branch.strip().upper(),
        "photo": Binary(image_bytes),
        "photoType": "image/jpeg",
        "createdAt": datetime.now(timezone.utc),
    }
    try:
        get_collection().insert_one(doc)
    except DuplicateKeyError:
        raise HTTPException(409, f"Roll number {roll} already exists")
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    return {"message": "Student saved", "rollNumber": roll}


@router.get("")
def list_students():
    try:
        docs = (
            get_collection()
            .find({}, {"photo": 0})
            .sort("createdAt", -1)
            .limit(500)
        )
        return [
            {
                "rollNumber": d["rollNumber"],
                "name": d["name"],
                "technology": d["technology"],
                "branch": d["branch"],
                "photoUrl": f"/students/{d['rollNumber']}/photo",
            }
            for d in docs
        ]
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")


@router.get("/{roll}/photo")
def get_photo(roll: str):
    try:
        doc = get_collection().find_one(
            {"rollNumber": roll.upper()}, {"photo": 1, "photoType": 1}
        )
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    if not doc:
        raise HTTPException(404, "Student not found")
    return Response(
        content=bytes(doc["photo"]),
        media_type=doc.get("photoType", "image/jpeg"),
        headers={"Cache-Control": "public, max-age=300"},
    )


@router.delete("/{roll}")
def delete_student(roll: str):
    try:
        res = get_collection().delete_one({"rollNumber": roll.upper()})
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    if res.deleted_count == 0:
        raise HTTPException(404, "Student not found")
    return {"message": "Deleted", "rollNumber": roll.upper()}
