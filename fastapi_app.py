"""
fastapi_app.py — ARB Bracket Identification System — Backend
============================================================
FastAPI server that loads the BracketEnsemble once at startup and
exposes HTTP endpoints for the Streamlit frontend.

Run:
    uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
"""

import io
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────────

BASE_DIR      = Path(__file__).parent
DB_PATH       = BASE_DIR / "brackets.json"
GNN_FP_PATH   = BASE_DIR / "models" / "fingerprints.json"
CLIP_FP_PATH  = BASE_DIR / "models" / "clip_fingerprints.json"
RESNET_CKPT   = BASE_DIR / "models" / "resnet_best.pt"
YOLO_PATH     = BASE_DIR / "runs" / "detect" / "train_final-2" / "weights" / "best.pt"

# ── Engine singleton ──────────────────────────────────────────────────────────

_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    print("[fastapi] Loading BracketEnsemble …")
    try:
        from ensemble import BracketEnsemble
        _engine = BracketEnsemble(
            gnn_fp_path      = GNN_FP_PATH  if GNN_FP_PATH.exists()  else None,
            clip_fp_path     = CLIP_FP_PATH if CLIP_FP_PATH.exists() else None,
            resnet_ckpt_path = RESNET_CKPT  if RESNET_CKPT.exists()  else None,
            db_path          = DB_PATH,
            yolo_path        = YOLO_PATH    if YOLO_PATH.exists()     else None,
        )
        print("[fastapi] Engine ready.")
    except Exception as exc:
        print(f"[fastapi] WARNING: Engine failed to load: {exc}")
        _engine = None
    yield
    _engine = None


app = FastAPI(title="ARB Bracket Identifier", version="1.0.0", lifespan=lifespan)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/status")
def status():
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not loaded")
    return {
        "encoder_mode": _engine.encoder.mode,
        "yolo_loaded":  _engine.detector.loaded,
        "gnn_loaded":   _engine.gnn_db is not None,
        "n_brackets":   len(_engine.part_numbers),
    }


@app.post("/identify")
async def identify(
    image:         UploadFile = File(...),
    material_code: str        = Form(default=""),
    thickness_mm:  float      = Form(default=0.0),
    mass_kg:       float      = Form(default=0.0),
):
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not loaded — check server logs")

    image_bytes = await image.read()

    metadata: dict = {}
    if material_code and material_code.strip():
        metadata["material_code"] = material_code.strip()
    if thickness_mm > 0:
        metadata["thickness_mm"] = thickness_mm
    if mass_kg > 0:
        metadata["mass_kg"] = mass_kg

    tmp_path: Optional[str] = None
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        pil_img.thumbnail((1280, 1280), Image.LANCZOS)

        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(tmp_fd)
        pil_img.save(tmp_path, "JPEG", quality=85)

        result = _engine.predict_from_image(
            tmp_path,
            metadata=metadata if metadata else None,
        )
        return JSONResponse(content=result)

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ── Dev entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=8000, reload=False)
