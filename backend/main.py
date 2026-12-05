import base64
import io
import os
from collections import Counter

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

from attendance import router as attendance_router
from auth import router as auth_router, seed_admin
from students import migrate_legacy_students
from students import router as students_router

app = FastAPI(title="Object Counter API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# Student data API (MongoDB) + web form served at /web/
app.include_router(students_router)
app.include_router(attendance_router)
app.include_router(auth_router)


@app.on_event("startup")
def _startup():
    seed_admin()  # first staff login if the users collection has none
    try:  # move students from the old `students` collection into `users`
        moved = migrate_legacy_students()
        if moved:
            print(f"Moved {moved} students from 'students' into 'users'")
    except Exception as e:
        print("student migration skipped:", e)

app.mount(
    "/web",
    StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True),
    name="web",
)

# Downloads automatically on first run. Use yolov8s.pt / yolov8m.pt for better accuracy.
model = YOLO("yolov8n.pt")


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    annotate: bool = Query(False, description="Return image with boxes drawn"),
    conf: float = Query(0.35, ge=0.05, le=0.95),
    classes: str = Query("", description="Comma-separated names, e.g. dog,cat. Empty = all"),
):
    data = await file.read()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    w, h = img.size

    wanted = [c.strip().lower() for c in classes.split(",") if c.strip()]
    class_ids = None
    if wanted:
        class_ids = [i for i, n in model.names.items() if n.lower() in wanted]
        if not class_ids:  # none of the requested names exist in this model
            return {"total": 0, "counts": {}, "detections": [], "width": w, "height": h}

    result = model.predict(img, conf=conf, classes=class_ids, verbose=False)[0]

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append(
            {
                "label": model.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 3),
                # normalized 0..1 so the app can draw on any screen size
                "box": [x1 / w, y1 / h, x2 / w, y2 / h],
            }
        )

    counts = dict(Counter(d["label"] for d in detections))
    response = {
        "total": len(detections),
        "counts": counts,
        "detections": detections,
        "width": w,
        "height": h,
    }

    if annotate:
        draw = ImageDraw.Draw(img)
        line = max(2, w // 300)
        for d in detections:
            x1, y1, x2, y2 = (
                d["box"][0] * w,
                d["box"][1] * h,
                d["box"][2] * w,
                d["box"][3] * h,
            )
            draw.rectangle([x1, y1, x2, y2], outline="#00E676", width=line)
            text = f'{d["label"]} {int(d["confidence"] * 100)}%'
            tb = draw.textbbox((x1, y1), text)
            draw.rectangle([tb[0], tb[1] - 4, tb[2] + 4, tb[3]], fill="#00E676")
            draw.text((x1 + 2, y1 - 2), text, fill="black")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        response["image_base64"] = base64.b64encode(buf.getvalue()).decode()

    return response
