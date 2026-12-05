"""Login / roles for the website.

ONE collection, `users`, holds both staff and students:
  staff   : { username, name, role: "staff", passwordHash, createdAt }
  student : { role: "student", rollNumber, name, technology, branch, gender, photo,
              embedding, createdAt,
              passwordHash  <- only exists once the student has a login }
Students log in with their rollNumber (no separate username); staff use their username.

POST /auth/login           {username, password, role}  -> token + user
POST /auth/register        {rollNumber, password}      -> student creates own account
GET  /auth/me              -> current user (+ student profile)
GET  /auth/me/attendance   -> a student's own attendance records
GET/POST/DELETE /auth/users[/{ident}?role=]  -> staff only

Environment variables:
  JWT_SECRET       long random string (REQUIRED in production, tokens are signed with it)
  STAFF_USERNAME   first staff account created when no staff exists (default: admin)
  STAFF_PASSWORD   its password                                      (default: admin123)
"""
import hashlib
import hmac
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

import jwt
from bson import ObjectId
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError, PyMongoError

from attendance import _record, get_attendance_collection
from students import STUDENT, get_collection, public

router = APIRouter(prefix="/auth", tags=["auth"])

_ITER = 200_000
TOKEN_HOURS = 12

_SECRET = os.getenv("JWT_SECRET")
if not _SECRET:
    _SECRET = secrets.token_hex(32)
    print("WARNING: JWT_SECRET is not set. Using a random secret, so everyone is "
          "logged out whenever the server restarts. Set JWT_SECRET in production.")

_fails: dict = {}  # "ip|username" -> [timestamps of recent failures]
MAX_FAILS, WINDOW = 5, 300


# ------------------------------------------------------------------ helpers
def users_col():
    """The single `users` collection (indexes are created in students.get_collection)."""
    return get_collection()


# never send these fields to the website
HIDE = {"passwordHash": 0, "photo": 0, "embedding": 0}


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITER)
    return f"pbkdf2_sha256${_ITER}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, it, salt, h = stored.split("$")
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(it))
        return hmac.compare_digest(dk.hex(), h)
    except Exception:
        return False


_DUMMY_HASH = hash_password("not-a-real-password")  # keeps timing similar for unknown users


def user_public(d: dict) -> dict:
    return {
        # staff -> username, students -> roll number
        "username": d.get("username") or d.get("rollNumber"),
        "name": d["name"],
        "role": d["role"],
        "rollNumber": d.get("rollNumber"),
    }


def make_token(user: dict) -> str:
    payload = {
        "sub": str(user["_id"]),
        "role": user["role"],
        "exp": datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS),
    }
    return jwt.encode(payload, _SECRET, algorithm="HS256")


def current_user(authorization: Optional[str] = Header(None)) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Please log in")
    token = authorization.split(" ", 1)[1].strip()
    try:
        data = jwt.decode(token, _SECRET, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Session expired. Please log in again")
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid session. Please log in again")
    try:
        user = users_col().find_one({"_id": ObjectId(data["sub"])}, {"photo": 0, "embedding": 0})
    except Exception:
        raise HTTPException(401, "Invalid session. Please log in again")
    if not user:  # account was deleted
        raise HTTPException(401, "Account no longer exists")
    return user


def staff_from_header(authorization: Optional[str]) -> dict:
    """For endpoints that are normally open but need a staff login for some actions."""
    user = current_user(authorization)
    if user["role"] != "staff":
        raise HTTPException(403, "Staff access only")
    return user


def require_staff(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "staff":
        raise HTTPException(403, "Staff access only")
    return user


def _check_lock(key: str):
    now = time.time()
    recent = [t for t in _fails.get(key, []) if now - t < WINDOW]
    _fails[key] = recent
    if len(recent) >= MAX_FAILS:
        raise HTTPException(429, "Too many failed attempts. Try again in a few minutes.")


def seed_admin():
    """Create the first staff account if there is none yet (called at startup)."""
    try:
        col = users_col()
        if col.count_documents({"role": "staff"}) > 0:
            return
        username = os.getenv("STAFF_USERNAME", "admin").strip().lower()
        password = os.getenv("STAFF_PASSWORD", "admin123")
        col.insert_one(
            {
                "username": username,
                "name": "Administrator",
                "role": "staff",
                "passwordHash": hash_password(password),
                "createdAt": datetime.now(timezone.utc),
            }
        )
        print(f"Created first staff account '{username}'. Change the password / "
              f"set STAFF_USERNAME and STAFF_PASSWORD env vars.")
    except Exception as e:  # MongoDB may not be configured yet
        print("seed_admin skipped:", e)


# ------------------------------------------------------------------- models
class LoginIn(BaseModel):
    username: str
    password: str
    role: Literal["staff", "student"]


class RegisterIn(BaseModel):
    rollNumber: str
    password: str = Field(min_length=6, max_length=100)


class UserIn(BaseModel):
    role: Literal["staff", "student"]
    name: str = ""
    username: Optional[str] = None  # staff only; students use their roll number
    rollNumber: Optional[str] = None  # students only
    password: str = Field(min_length=6, max_length=100)


# ---------------------------------------------------------------- endpoints
def _find_login(role: str, ident: str):
    """Students are looked up by rollNumber, staff by username."""
    proj = {"photo": 0, "embedding": 0}
    col = users_col()
    if role == "student":
        return col.find_one({"role": "student", "rollNumber": ident.strip().upper()}, proj)
    return col.find_one({"role": "staff", "username": ident.strip().lower()}, proj)


@router.post("/login")
def login(body: LoginIn, request: Request):
    ident = body.username.strip()
    key = f"{request.client.host if request.client else '?'}|{ident.lower()}"
    _check_lock(key)
    other = "staff" if body.role == "student" else "student"
    try:
        doc = _find_login(body.role, ident)
        stored = doc.get("passwordHash") if doc else None
        ok = verify_password(body.password, stored or _DUMMY_HASH)
        if not doc or not stored or not ok:
            # right password but wrong tab? give a helpful hint instead of a generic error
            wrong = _find_login(other, ident)
            if wrong and wrong.get("passwordHash") and verify_password(body.password, wrong["passwordHash"]):
                raise HTTPException(
                    403, f"This is a {other} account. Select '{other.title()}' to log in."
                )
            _fails.setdefault(key, []).append(time.time())
            raise HTTPException(401, "Invalid username or password")
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    _fails.pop(key, None)
    return {"token": make_token(doc), "user": user_public(doc)}


@router.post("/register")
def register_student(body: RegisterIn):
    """A student creates their own login. Their record (added by staff) lives in the
    same `users` collection, so this just sets a password on it."""
    roll = body.rollNumber.strip().upper()
    try:
        col = users_col()
        student = col.find_one({**STUDENT, "rollNumber": roll}, {"photo": 0, "embedding": 0})
        if not student:
            raise HTTPException(
                404, "Roll number not found. Ask your staff to register you first."
            )
        if student.get("passwordHash"):
            raise HTTPException(409, "An account already exists for this roll number. Please log in.")
        col.update_one(
            {"_id": student["_id"]}, {"$set": {"passwordHash": hash_password(body.password)}}
        )
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    return {"token": make_token(student), "user": user_public(student)}


@router.get("/me")
def me(user: dict = Depends(current_user)):
    out = {"user": user_public(user), "student": None}
    if user["role"] == "student" and user.get("rollNumber"):
        out["student"] = public(user)
    return out


@router.get("/me/attendance")
def my_attendance(user: dict = Depends(current_user)):
    if user["role"] != "student" or not user.get("rollNumber"):
        raise HTTPException(403, "Student accounts only")
    try:
        docs = (
            get_attendance_collection()
            .find({"rollNumber": user["rollNumber"]})
            .sort("markedAt", -1)
            .limit(500)
        )
        return [_record(d) for d in docs]
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")


# ------------------------------------------------------ staff: manage users
@router.get("/users")
def list_users(_: dict = Depends(require_staff)):
    try:
        docs = (
            users_col()
            .find({"passwordHash": {"$exists": True}}, HIDE)
            .sort("createdAt", -1)
            .limit(1000)
        )
        return [user_public(d) for d in docs]
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")


@router.post("/users")
def create_user(body: UserIn, _: dict = Depends(require_staff)):
    col = users_col()
    try:
        if body.role == "student":
            roll = (body.rollNumber or "").strip().upper()
            if not roll:
                raise HTTPException(400, "Roll number is required for a student")
            student = col.find_one({**STUDENT, "rollNumber": roll}, {"photo": 0, "embedding": 0})
            if not student:
                raise HTTPException(404, f"Roll number {roll} is not registered as a student")
            if student.get("passwordHash"):
                raise HTTPException(409, f"{roll} already has a login")
            col.update_one(
                {"_id": student["_id"]}, {"$set": {"passwordHash": hash_password(body.password)}}
            )
            return user_public(student)

        username = (body.username or "").strip().lower()
        name = body.name.strip()
        if not username or not name:
            raise HTTPException(400, "Username and name are required for staff")
        doc = {
            "username": username,
            "name": name,
            "role": "staff",
            "passwordHash": hash_password(body.password),
            "createdAt": datetime.now(timezone.utc),
        }
        col.insert_one(doc)
        return user_public(doc)
    except DuplicateKeyError:
        raise HTTPException(409, "That username is already taken")
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")


@router.delete("/users/{ident}")
def delete_user(
    ident: str,
    role: Literal["staff", "student"] = Query(...),
    me: dict = Depends(require_staff),
):
    """Staff login -> deleted. Student login -> only the password is removed
    (the student record, photo and attendance stay). `ident` is the staff
    username or the student's roll number."""
    try:
        col = users_col()
        doc = _find_login(role, ident)
        if not doc or not doc.get("passwordHash"):
            raise HTTPException(404, "User not found")
        if doc["_id"] == me["_id"]:
            raise HTTPException(400, "You cannot delete your own account")
        if role == "student":
            col.update_one({"_id": doc["_id"]}, {"$unset": {"passwordHash": ""}})
        else:
            col.delete_one({"_id": doc["_id"]})
    except PyMongoError as e:
        raise HTTPException(503, f"Database error: {e}")
    return {"message": "Deleted", "username": ident, "role": role}
