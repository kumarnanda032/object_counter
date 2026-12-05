"""Face detection + recognition using OpenCV's built-in models (no extra heavy libraries).

- Detector  : YuNet  (~230 KB)
- Recognizer: SFace  (~37 MB) -> 128-d face embedding
Models are downloaded once into ./models (at Docker build time, or on first use).
"""
import io
import os
import threading
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "detector": (
        "face_detection_yunet_2023mar.onnx",
        f"{_BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        50_000,
    ),
    "recognizer": (
        "face_recognition_sface_2021dec.onnx",
        f"{_BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        5_000_000,
    ),
}

_lock = threading.Lock()
_det = None
_rec = None


def _ensure(name: str) -> str:
    fname, url, min_size = MODELS[name]
    path = os.path.join(MODEL_DIR, fname)
    if os.path.exists(path) and os.path.getsize(path) >= min_size:
        return path
    os.makedirs(MODEL_DIR, exist_ok=True)
    tmp = path + ".part"
    try:
        urllib.request.urlretrieve(url, tmp)
    except Exception as e:
        raise RuntimeError(f"Could not download face model {fname}: {e}")
    if os.path.getsize(tmp) < min_size:
        os.remove(tmp)
        raise RuntimeError(f"Downloaded face model {fname} looks invalid")
    os.replace(tmp, path)
    return path


def download_models():
    _ensure("detector")
    _ensure("recognizer")


def _load():
    global _det, _rec
    if _det is not None and _rec is not None:
        return
    with _lock:
        if _det is not None and _rec is not None:
            return
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError(
                "This OpenCV build has no face detection/recognition (needs OpenCV >= 4.5.4)"
            )
        det_path = _ensure("detector")
        rec_path = _ensure("recognizer")
        _det = cv2.FaceDetectorYN.create(det_path, "", (320, 320), 0.7, 0.3, 5000)
        _rec = cv2.FaceRecognizerSF.create(rec_path, "")


def decode_image(data: bytes, max_side: int = 1280) -> np.ndarray:
    """Bytes -> BGR numpy image (EXIF-rotated, limited size)."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((max_side, max_side))
    return np.array(img)[:, :, ::-1].copy()


def detect_faces(bgr: np.ndarray) -> np.ndarray:
    _load()
    h, w = bgr.shape[:2]
    with _lock:
        _det.setInputSize((w, h))
        _, faces = _det.detect(bgr)
    return np.empty((0, 15), dtype=np.float32) if faces is None else faces


def largest_face(faces: np.ndarray) -> np.ndarray:
    return faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]


def embed(bgr: np.ndarray, face: np.ndarray) -> np.ndarray:
    _load()
    with _lock:
        aligned = _rec.alignCrop(bgr, face)
        feat = _rec.feature(aligned)
    v = feat.flatten().astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def embedding_from_bytes(data: bytes):
    """Return a normalized embedding (list of floats) for the largest face, or None."""
    bgr = decode_image(data)
    faces = detect_faces(bgr)
    if len(faces) == 0:
        return None
    return embed(bgr, largest_face(faces)).tolist()


# Smallest usable face (width in pixels of the decoded image, which is limited to
# 1280px). Tiny faces (e.g. a full-body photo) give unreliable embeddings, and
# unreliable embeddings are what cause one person to be matched as another.
MIN_FACE_PX_ENROLL = 80
MIN_FACE_PX_SCAN = 60


def analyze_enrollment(data: bytes):
    """Check a registration photo. Returns (embedding or None, problem or None).

    problem is a message for the user when the photo must be replaced:
    the face is too small, or there is more than one face."""
    bgr = decode_image(data)
    faces = detect_faces(bgr)
    if len(faces) == 0:
        return None, None  # saved without face data; the caller warns
    areas = faces[:, 2] * faces[:, 3]
    order = np.argsort(-areas)
    face = faces[order[0]]
    if float(face[2]) < MIN_FACE_PX_ENROLL:
        return None, (
            "The face is too small in this photo. Use a close-up photo of the face "
            "(head and shoulders), not a full-body picture."
        )
    if len(faces) > 1 and float(areas[order[1]]) > 0.5 * float(areas[order[0]]):
        return None, "More than one face found. Use a photo with only this person."
    return embed(bgr, face).tolist(), None
