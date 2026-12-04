import io
import os
from datetime import datetime, timezone

import certifi
import numpy as np
from bson import Binary
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps
from pymongo import ASCENDING, MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError

import face_engine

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


def public(d: dict) -> dict:
    return {
        "rollNumber": d["rollNumber"],
        "name": d["name"],
        "technology": d["technology"],
        "branch": d["branch"],
        "photoUrl": f"/students/{d['rollNumber']}/photo",
    }


def safe_embedding(image_bytes: bytes):
    """Embedding or None. Never blocks saving a student."""
    try:
        return face_engine.embedding_from_bytes(image_bytes)
    except Exception as e:
        print("Face embedding failed:", e)
        return None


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
    embedding = safe_embedding(image_bytes)
    doc = {
        "rollNumber": roll,
        "name": name.strip(),
        "technology": technology.strip(),
        "branch": branch.strip().upper(),
        "photo": Binary(image_bytes),
        "photoType": "image/jpeg",
        "embedding": embedding,  # None when no face was found
        "createdAt": datetime.now(timezone.utc),
    }
    try:
        get_collection().insert_one(doc)
    except DuplicateKeyError:
        raise HTTPException(409, f"Roll number {roll} already exists")
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    return {
        "message": "Student saved",
        "rollNumber": roll,
        "faceDetected": embedding is not None,
    }


@router.get("")
def list_students():
    try:
        docs = (
            get_collection()
            .find({}, {"photo": 0, "embedding": 0})
            .sort("createdAt", -1)
            .limit(500)
        )
        return [public(d) for d in docs]
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")


def backfill_embeddings(col, limit: int = 50):
    """Compute embeddings for students saved before face matching existed."""
    for d in col.find({"embedding": {"$exists": False}}, {"photo": 1}).limit(limit):
        emb = safe_embedding(bytes(d["photo"]))
        col.update_one({"_id": d["_id"]}, {"$set": {"embedding": emb}})


def _norm_box(f, w: int, h: int):
    """Face box -> normalized [x1, y1, x2, y2] (0..1)."""
    x, y, bw, bh = [float(v) for v in f[:4]]
    return [
        round(max(0.0, x / w), 4),
        round(max(0.0, y / h), 4),
        round(min(1.0, (x + bw) / w), 4),
        round(min(1.0, (y + bh) / h), 4),
    ]


@router.post("/identify")
def identify(
    file: UploadFile = File(...),
    threshold: float = Query(0.40, ge=0.1, le=0.9, description="Min cosine similarity"),
):
    """Detect faces (max 5, largest first) and match each one to a registered student.

    Top-level fields describe the largest face; `faces` has one entry per face with
    its box, so the app can draw labelled boxes on the live camera view.
    """
    data = file.file.read()
    try:
        bgr = face_engine.decode_image(data)
        faces = face_engine.detect_faces(bgr)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    except Exception:
        raise HTTPException(400, "Invalid image file")

    h, w = bgr.shape[:2]
    base = {
        "matched": False,
        "facesFound": int(len(faces)),
        "threshold": threshold,
        "score": None,
        "student": None,
        "candidates": [],
        "faces": [],
    }
    if len(faces) == 0:
        print("[identify] no face found")
        return base

    order = np.argsort(-(faces[:, 2] * faces[:, 3]))[:5]  # largest first
    boxes = [_norm_box(faces[i], w, h) for i in order]
    queries = [face_engine.embed(bgr, faces[i]) for i in order]

    try:
        col = get_collection()
        backfill_embeddings(col)
        docs = list(
            col.find({"embedding": {"$exists": True, "$ne": None}}, {"photo": 0})
        )
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")

    candidates = []
    if docs:
        mat = np.array([d["embedding"] for d in docs], dtype=np.float32)
        face_results = []
        for k, q in enumerate(queries):
            scores = mat @ q  # normalized embeddings -> cosine similarity
            bi = int(np.argmax(scores))
            best = float(scores[bi])
            ok = best >= threshold
            face_results.append(
                {
                    "box": boxes[k],
                    "matched": ok,
                    "score": round(best, 4),
                    "student": public(docs[bi]) if ok else None,
                }
            )
            if k == 0:
                top = np.argsort(-scores)[:3]
                candidates = [
                    {"student": public(docs[i]), "score": round(float(scores[i]), 4)}
                    for i in top
                ]
    else:
        face_results = [
            {"box": b, "matched": False, "score": None, "student": None} for b in boxes
        ]

    main = face_results[0]
    print(
        f"[identify] faces={len(faces)} largest -> "
        f"{main['student']['rollNumber'] if main['student'] else 'UNKNOWN'} "
        f"score={main['score']}"
    )
    return {
        "matched": main["matched"],
        "facesFound": int(len(faces)),
        "threshold": threshold,
        "score": main["score"],
        "student": main["student"],
        "candidates": candidates,
        "faces": face_results,
    }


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