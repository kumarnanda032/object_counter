import csv
import io
import os
import re
from datetime import datetime, timezone

import certifi
import numpy as np
from bson import Binary
from typing import Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from PIL import Image, ImageOps
from pymongo import ASCENDING, MongoClient
from pymongo.errors import DuplicateKeyError, OperationFailure, PyMongoError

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
    # students AND staff both live in the single "users" collection
    col = _client[os.getenv("MONGODB_DB", "college")]["users"]
    if not _indexed:
        # Everyone (staff and students) now logs in with a roll number; the old
        # `username` field is gone. Drop its indexes and migrate existing accounts.
        for old in ("username_1", "username_unique_partial"):
            try:
                col.drop_index(old)
            except OperationFailure:
                pass
        # older staff accounts only had a username -> it becomes their roll number
        for d in col.find({"username": {"$exists": True}, "rollNumber": {"$exists": False}},
                          {"username": 1}):
            col.update_one({"_id": d["_id"]},
                           {"$set": {"rollNumber": str(d["username"]).strip().upper()}})
        col.update_many({"username": {"$exists": True}}, {"$unset": {"username": ""}})
        # unique roll number for every account (staff and students)
        col.create_index(
            [("rollNumber", ASCENDING)],
            unique=True,
            name="rollNumber_unique_partial",
            partialFilterExpression={"rollNumber": {"$type": "string"}},
        )
        _indexed = True
    return col


# every student query is limited to role = "student" (the collection also holds staff)
STUDENT = {"role": "student"}


def migrate_legacy_students() -> int:
    """One-time copy of documents from the old `students` collection into `users`.
    Safe to run on every start: rolls already in `users` are skipped."""
    users = get_collection()
    legacy = users.database["students"]
    if legacy.estimated_document_count() == 0:
        return 0
    have = {d["rollNumber"] for d in users.find(STUDENT, {"rollNumber": 1})}
    rolls = [str(d["rollNumber"]).strip().upper()
             for d in legacy.find({}, {"rollNumber": 1}) if d.get("rollNumber")]
    missing = [r for r in rolls if r not in have]
    moved = 0
    for d in legacy.find({"rollNumber": {"$in": missing}}):
        roll = str(d["rollNumber"]).strip().upper()
        d.pop("_id", None)
        d.pop("username", None)
        d.update({"rollNumber": roll, "role": "student"})
        try:
            users.insert_one(d)
            moved += 1
        except DuplicateKeyError:
            pass
    return moved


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
        "gender": d.get("gender"),
        "photoUrl": f"/students/{d['rollNumber']}/photo",
    }


def enroll_embedding(raw_bytes: bytes):
    """Face data for a registration photo, computed from the ORIGINAL upload (not the
    500px copy that gets stored) so small details are not lost.

    Raises HTTP 422 when the photo is unusable (face too small / several faces).
    Returns None when no face is found or the face models are unavailable."""
    try:
        emb, problem = face_engine.analyze_enrollment(raw_bytes)
    except Exception as e:  # models missing, bad file ... never block saving
        print(f"[students] enrollment analysis failed: {e}")
        return None
    if problem:
        raise HTTPException(422, problem)
    return emb


def safe_embedding(image_bytes: bytes):
    """Embedding or None. Never blocks saving a student."""
    try:
        return face_engine.embedding_from_bytes(image_bytes)
    except Exception as e:
        print("Face embedding failed:", e)
        return None


GENDERS = {"male": "Male", "female": "Female", "other": "Other"}


@router.post("")
def add_student(
    rollNumber: str = Form(...),
    name: str = Form(...),
    technology: str = Form(...),
    branch: str = Form(...),
    photo: UploadFile = File(...),
    gender: Optional[str] = Form(None),
    role: str = Form("student"),
    password: Optional[str] = Form(None),
    authorization: Optional[str] = Header(None),
):
    """Register a person with a photo.

    role/password/gender are optional so the mobile app (which sends only the
    original fields) keeps working. Creating a staff account or setting a
    password needs a staff login (Authorization: Bearer ...).
    """
    roll = rollNumber.strip().upper()
    if not (roll and name.strip() and technology.strip() and branch.strip()):
        raise HTTPException(400, "All fields are required")
    if not (photo.content_type or "").startswith("image/"):
        raise HTTPException(400, "Profile pic must be an image")

    role = (role or "student").strip().lower()
    if role not in ("student", "staff"):
        raise HTTPException(400, "Role must be student or staff")
    gender_clean = None
    if gender and gender.strip():
        gender_clean = GENDERS.get(gender.strip().lower())
        if not gender_clean:
            raise HTTPException(400, "Gender must be Male, Female or Other")
    password = password or None
    if password is not None and len(password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters")

    if role == "staff" or password:
        from auth import hash_password, staff_from_header  # imported here: auth imports this module

        staff_from_header(authorization)  # only logged-in staff may do this
    if role == "staff" and not password:
        raise HTTPException(400, "A password is required for a staff account")

    raw = photo.file.read()
    embedding = enroll_embedding(raw)
    image_bytes = compress_image(raw)
    doc = {
        "role": role,
        "rollNumber": roll,
        "name": name.strip(),
        "technology": technology.strip(),
        "branch": branch.strip().upper(),
        "gender": gender_clean,
        "photo": Binary(image_bytes),
        "photoType": "image/jpeg",
        "embedding": embedding,  # None when no face was found
        "createdAt": datetime.now(timezone.utc),
    }
    if password:
        doc["passwordHash"] = hash_password(password)
    try:
        get_collection().insert_one(doc)
    except DuplicateKeyError:
        raise HTTPException(409, f"Roll number {roll} already exists")
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    return {
        "message": f"{role.title()} saved",
        "rollNumber": roll,
        "role": role,
        "loginCreated": bool(password),
        "faceDetected": embedding is not None,
    }


# ---------------------------------------------------------------- bulk upload
# Photos are NOT part of the bulk file: add the people first, then add each photo
# from the dashboard ("Add photo" on the student's card).
BULK_COLUMNS = ["rollNumber", "name", "technology", "branch", "gender", "role", "password"]
BULK_MAX_ROWS = 500
_HEADER_ALIASES = {
    "rollnumber": "rollNumber", "roll": "rollNumber", "rollno": "rollNumber",
    "name": "name", "technology": "technology", "branch": "branch",
    "gender": "gender", "role": "role", "password": "password",
}  # any other column (e.g. an old imageUrl column) is ignored


@router.get("/bulk/template")
def bulk_template():
    """CSV template for bulk upload (opens in Excel / Google Sheets)."""
    rows = [
        BULK_COLUMNS,
        ["22A91A0501", "Example Student", "Python", "CSE", "Male", "student", ""],
        ["22A91A0502", "Another Student", "Java", "IT", "Female", "student", "pass1234"],
    ]
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return Response(
        content="\ufeff" + buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="students_bulk_template.csv"'},
    )


@router.post("/bulk")
def bulk_upload(file: UploadFile = File(...), authorization: Optional[str] = Header(None)):
    """Add many people from a CSV (no photos). Staff login required.

    Returns a per-row result so the page can show what failed."""
    from auth import hash_password, staff_from_header  # imported here: auth imports this module

    staff_from_header(authorization)
    raw = file.file.read()
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(400, "CSV file is too large")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise HTTPException(400, "The CSV file is empty")
    cols = [_HEADER_ALIASES.get(re.sub(r"[^a-z]", "", h.lower())) for h in header]
    missing = [c for c in ("rollNumber", "name", "technology", "branch") if c not in cols]
    if missing:
        raise HTTPException(400, "Missing column(s): " + ", ".join(missing) + ". Use the template.")

    rows = []  # (line number, dict)
    for i, r in enumerate(reader, start=2):
        if not any(c.strip() for c in r):
            continue
        rows.append((i, {c: (r[j].strip() if j < len(r) else "") for j, c in enumerate(cols) if c}))
    if not rows:
        raise HTTPException(400, "No data rows found")
    if len(rows) > BULK_MAX_ROWS:
        raise HTTPException(400, f"Too many rows ({len(rows)}). Maximum is {BULK_MAX_ROWS} per upload.")

    col = get_collection()
    try:
        existing = {d["rollNumber"] for d in col.find({}, {"rollNumber": 1}) if d.get("rollNumber")}
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")

    results, added, seen = [], 0, set()
    for line, d in rows:
        roll = d.get("rollNumber", "").upper()
        res = {"line": line, "rollNumber": roll, "status": "error", "message": ""}
        results.append(res)
        try:
            role = (d.get("role") or "student").lower()
            gender_raw = d.get("gender", "")
            gender = GENDERS.get(gender_raw.lower()) if gender_raw else None
            password = d.get("password") or None
            if not (roll and d.get("name") and d.get("technology") and d.get("branch")):
                raise ValueError("rollNumber, name, technology and branch are required")
            if role not in ("student", "staff"):
                raise ValueError("Role must be student or staff")
            if gender_raw and not gender:
                raise ValueError("Gender must be Male, Female or Other")
            if password is not None and len(password) < 6:
                raise ValueError("Password must be at least 6 characters")
            if role == "staff" and not password:
                raise ValueError("A password is required for a staff account")
            if roll in seen:
                raise ValueError("Duplicate roll number in this file")
            if roll in existing:
                raise ValueError("Roll number already exists")
            seen.add(roll)
            doc = {
                "role": role,
                "rollNumber": roll,
                "name": d["name"],
                "technology": d["technology"],
                "branch": d["branch"].upper(),
                "gender": gender,
                "embedding": None,  # no photo yet; set when the photo is added
                "createdAt": datetime.now(timezone.utc),
            }
            if password:
                doc["passwordHash"] = hash_password(password)
            col.insert_one(doc)
            added += 1
            res["status"] = "ok"
            res["message"] = "Added (add the photo from the student list)"
        except DuplicateKeyError:
            res["message"] = "Roll number already exists"
        except ValueError as e:
            res["message"] = str(e)
        except PyMongoError as e:
            res["message"] = f"Database error: {e}"
    return {"total": len(results), "added": added, "failed": len(results) - added, "results": results}


@router.get("")
def list_students():
    try:
        docs = (
            get_collection()
            .find(STUDENT, {"photo": 0, "embedding": 0, "passwordHash": 0})
            .sort("createdAt", -1)
            .limit(500)
        )
        return [public(d) for d in docs]
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")


def backfill_embeddings(col, limit: int = 50):
    """Compute embeddings for students saved before face matching existed."""
    for d in col.find({**STUDENT, "embedding": {"$exists": False}, "photo": {"$exists": True}},
                       {"photo": 1}).limit(limit):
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
            col.find(
                {**STUDENT, "embedding": {"$exists": True, "$ne": None}},
                {"photo": 0, "passwordHash": 0},
            )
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
            {**STUDENT, "rollNumber": roll.upper()}, {"photo": 1, "photoType": 1}
        )
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    if not doc or not doc.get("photo"):
        raise HTTPException(404, "Photo not found")
    return Response(
        content=bytes(doc["photo"]),
        media_type=doc.get("photoType", "image/jpeg"),
        headers={"Cache-Control": "public, max-age=300"},
    )


@router.put("/{roll}/photo")
def set_photo(
    roll: str,
    photo: UploadFile = File(...),
    authorization: Optional[str] = Header(None),
):
    """Add or replace a student's photo (staff only) and refresh their face data."""
    from auth import staff_from_header  # imported here: auth imports this module

    staff_from_header(authorization)
    if not (photo.content_type or "").startswith("image/"):
        raise HTTPException(400, "Profile pic must be an image")
    raw = photo.file.read()
    embedding = enroll_embedding(raw)
    image_bytes = compress_image(raw)
    try:
        res = get_collection().update_one(
            {**STUDENT, "rollNumber": roll.strip().upper()},
            {"$set": {"photo": Binary(image_bytes), "photoType": "image/jpeg", "embedding": embedding}},
        )
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    if res.matched_count == 0:
        raise HTTPException(404, "Student not found")
    return {"message": "Photo saved", "rollNumber": roll.strip().upper(),
            "faceDetected": embedding is not None}


class StudentUpdate(BaseModel):
    name: Optional[str] = None
    technology: Optional[str] = None
    branch: Optional[str] = None
    gender: Optional[str] = None      # "" clears it
    password: Optional[str] = None    # sets / resets the login password


@router.put("/{roll}")
def update_student(roll: str, body: StudentUpdate, authorization: Optional[str] = Header(None)):
    """Edit a student's details (staff only). The roll number itself cannot change."""
    from auth import hash_password, staff_from_header  # imported here: auth imports this module

    staff_from_header(authorization)
    roll = roll.strip().upper()
    changes = {}
    for field in ("name", "technology", "branch"):
        val = getattr(body, field)
        if val is not None:
            val = val.strip()
            if not val:
                raise HTTPException(400, f"{field.title()} cannot be empty")
            changes[field] = val.upper() if field == "branch" else val
    if body.gender is not None:
        g = body.gender.strip()
        if g:
            g = GENDERS.get(g.lower())
            if not g:
                raise HTTPException(400, "Gender must be Male, Female or Other")
        changes["gender"] = g or None
    if body.password:
        if len(body.password) < 6:
            raise HTTPException(400, "Password must be at least 6 characters")
        changes["passwordHash"] = hash_password(body.password)
    if not changes:
        raise HTTPException(400, "Nothing to update")
    try:
        res = get_collection().update_one({**STUDENT, "rollNumber": roll}, {"$set": changes})
        if res.matched_count == 0:
            raise HTTPException(404, "Student not found")
        # attendance rows keep a copy of the student's details; keep them in step
        copy = {k: v for k, v in changes.items() if k in ("name", "technology", "branch")}
        if copy:
            from attendance import get_attendance_collection  # imported here: attendance imports this module
            get_attendance_collection().update_many({"rollNumber": roll}, {"$set": copy})
        doc = get_collection().find_one({**STUDENT, "rollNumber": roll},
                                        {"photo": 0, "embedding": 0, "passwordHash": 0})
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    return {"message": "Student updated", **public(doc)}


@router.delete("/{roll}")
def delete_student(roll: str):
    try:
        res = get_collection().delete_one({**STUDENT, "rollNumber": roll.upper()})
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    if res.deleted_count == 0:
        raise HTTPException(404, "Student not found")
    return {"message": "Deleted", "rollNumber": roll.upper()}