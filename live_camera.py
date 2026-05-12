"""
live_camera.py — ARB Bracket Identification System
====================================================
Live camera GUI using Ultralytics built-in stream with full ensemble.

YOLO runs on every frame via model.predict(stream=True).
Full CLIP + ensemble fusion runs every PREDICT_EVERY frames.
Box is drawn from every YOLO result; predictions update at ensemble cadence.

Controls:
    SPACE  — lock / unlock prediction
    S      — save snapshot + result JSON to snapshots/
    Q/ESC  — quit

Usage:
    python live_camera.py
    python live_camera.py --camera 1        # second camera
    python live_camera.py --every 10        # ensemble every 10 frames (default)
    python live_camera.py --no-yolo         # CLIP-only fallback mode
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR      = Path(__file__).parent
DB_PATH       = BASE_DIR / "brackets.json"
GNN_FP_PATH   = BASE_DIR / "models" / "fingerprints.json"
CLIP_FP_PATH  = BASE_DIR / "models" / "clip_fingerprints.json"
RESNET_CKPT   = BASE_DIR / "models" / "resnet_best.pt"
YOLO_PATH = BASE_DIR / "runs" / "detect" / "train_final-2" / "weights" / "best.pt"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"

# ── Colours (BGR for OpenCV) ───────────────────────────────────────────────────

C_WHITE  = (0, 255, 255)
C_NAVY   = (128,  30,   0)   # dark navy label background
C_GREEN  = ( 50, 205,  50)
C_ORANGE = (  0, 165, 255)
C_RED    = (  0,  60, 220)
C_GRAY   = (120, 120, 120)
C_YELLOW = (  0, 220, 220)
C_BLACK  = (  0,   0,   0)

FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

PREDICT_EVERY  = 10     # run full ensemble every N frames
CONF_THRESHOLD = 0.80   # auto-accept threshold
YOLO_CONF      = 0.10   # YOLO detection confidence
CROP_PADDING   = 0.10   # 10% padding around detected box
NO_DETECT_TTL  = 5      # frames before stale box is cleared


# ── Engine loader ─────────────────────────────────────────────────────────────

def load_engine(use_yolo: bool = True):
    if not DB_PATH.exists():
        print(f"ERROR: brackets.json not found at {DB_PATH}")
        print("  Run: python run_pipeline.py build_db")
        sys.exit(1)

    from ensemble import BracketEnsemble

    if use_yolo:
        if YOLO_PATH.exists():
            yolo = YOLO_PATH
            print(f"YOLO weights found: {YOLO_PATH}")
        else:
            yolo = None
            print(f"WARNING: YOLO weights NOT found at {YOLO_PATH}")
            print("  Running CLIP-only mode")
    else:
        yolo = None
        print("YOLO disabled by --no-yolo flag")

    print("Loading ensemble engine …")
    engine = BracketEnsemble(
        gnn_fp_path      = GNN_FP_PATH  if GNN_FP_PATH.exists()  else None,
        clip_fp_path     = CLIP_FP_PATH if CLIP_FP_PATH.exists() else None,
        resnet_ckpt_path = RESNET_CKPT  if RESNET_CKPT.exists()  else None,
        db_path          = DB_PATH,
        yolo_path        = yolo,
    )
    print("Engine ready.\n")
    return engine


# ── Drawing helpers ───────────────────────────────────────────────────────────

def _draw_box(frame, x1, y1, x2, y2, part_id: str, conf: float):
    """White bounding box (thickness 2) with dark navy label."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), C_WHITE, 2)
    label = f"{part_id}  {conf:.0%}"
    (tw, th), _ = cv2.getTextSize(label, FONT_BOLD, 0.50, 1)

    # Horizontal: anchor left unless label would overlap the results panel (x > 620)
    if x1 + tw + 10 > 620:
        lx1 = max(0, x2 - tw - 10)
    else:
        lx1 = x1

    # Vertical: draw above box unless label would go above the frame top
    if y1 - th - 10 < 0:
        ly1 = y2
        ly2 = y2 + th + 10
        text_y = y2 + th + 4
    else:
        ly1 = y1 - th - 10
        ly2 = y1
        text_y = y1 - 4

    lx2 = lx1 + tw + 10
    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), C_NAVY, -1)
    cv2.putText(frame, label, (lx1 + 5, text_y),
                FONT_BOLD, 0.50, C_WHITE, 1, cv2.LINE_AA)


def _draw_results_panel(frame, results, models_used, yolo_detected,
                        inference_ms, locked):
    """Semi-transparent right-side panel with Top-3 results."""
    h, w      = frame.shape[:2]
    panel_x   = w - 300
    panel_w   = 290

    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x - 8, 0), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    y = 24
    status       = "LOCKED" if locked else "LIVE"
    status_color = C_YELLOW if locked else C_GREEN
    cv2.putText(frame, "ARB BRACKET ID", (panel_x, y),
                FONT_BOLD, 0.55, C_WHITE, 1, cv2.LINE_AA)
    y += 20
    cv2.putText(frame, status, (panel_x, y),
                FONT_BOLD, 0.45, status_color, 1, cv2.LINE_AA)
    y += 24
    cv2.line(frame, (panel_x - 8, y), (w, y), (80, 80, 80), 1)
    y += 14

    if not results:
        cv2.putText(frame, "No prediction yet", (panel_x, y),
                    FONT, 0.40, C_GRAY, 1, cv2.LINE_AA)
        return

    top         = results[0]
    conf        = top["confidence"]
    badge_text  = "AUTO-ACCEPT" if top["auto_accept"] else "FLAG REVIEW"
    badge_color = C_GREEN if top["auto_accept"] else C_ORANGE

    cv2.rectangle(frame, (panel_x - 8, y - 12), (w, y + 8), badge_color, -1)
    cv2.putText(frame, badge_text, (panel_x, y),
                FONT_BOLD, 0.45, C_WHITE, 1, cv2.LINE_AA)
    y += 22

    cv2.putText(frame, top["part_id"], (panel_x, y),
                FONT_BOLD, 0.70, C_WHITE, 1, cv2.LINE_AA)
    y += 22

    title = (top.get("title") or "")[:32]
    if title:
        cv2.putText(frame, title, (panel_x, y), FONT, 0.36, C_GRAY, 1, cv2.LINE_AA)
        y += 18

    # Confidence bar
    bar_w  = 200
    filled = int(bar_w * conf)
    cv2.rectangle(frame, (panel_x, y), (panel_x + bar_w, y + 14), (60, 60, 60), -1)
    cv2.rectangle(frame, (panel_x, y), (panel_x + filled, y + 14), badge_color, -1)
    cv2.putText(frame, f"{conf*100:.1f}%", (panel_x + bar_w + 6, y + 12),
                FONT, 0.38, C_WHITE, 1, cv2.LINE_AA)
    y += 22

    cv2.line(frame, (panel_x - 8, y), (w, y), (60, 60, 60), 1)
    y += 14

    cv2.putText(frame, "Top 3 candidates", (panel_x, y),
                FONT, 0.36, C_GRAY, 1, cv2.LINE_AA)
    y += 16

    rank_colors = [C_GREEN, C_ORANGE, C_RED]
    for i, r in enumerate(results[:3]):
        cv2.putText(frame, f"{i+1}. {r['part_id']}", (panel_x, y),
                    FONT, 0.42, C_WHITE, 1, cv2.LINE_AA)
        y += 16
        filled_b = int(180 * r["confidence"])
        cv2.rectangle(frame, (panel_x, y), (panel_x + 180, y + 14), (60, 60, 60), -1)
        cv2.rectangle(frame, (panel_x, y), (panel_x + filled_b, y + 14), rank_colors[i], -1)
        y += 20

    cv2.line(frame, (panel_x - 8, y), (w, y), (60, 60, 60), 1)
    y += 14
    cv2.putText(frame, "Models: " + " | ".join(models_used),
                (panel_x, y), FONT, 0.33, C_GRAY, 1, cv2.LINE_AA)
    y += 16
    yolo_text = "YOLO: detected" if yolo_detected else "YOLO: full frame"
    yolo_col  = C_GREEN if yolo_detected else C_GRAY
    cv2.putText(frame, yolo_text, (panel_x, y), FONT, 0.33, yolo_col, 1, cv2.LINE_AA)
    y += 16
    cv2.putText(frame, f"Inference: {inference_ms}ms",
                (panel_x, y), FONT, 0.33, C_GRAY, 1, cv2.LINE_AA)


def _draw_controls(frame):
    h, w  = frame.shape[:2]
    hints = ["SPACE = lock/unlock", "S = save snapshot", "Q / ESC = quit"]
    y     = h - 10
    for hint in reversed(hints):
        (tw, th), _ = cv2.getTextSize(hint, FONT, 0.38, 1)
        cv2.rectangle(frame, (4, y - th - 4), (tw + 12, y + 4), C_BLACK, -1)
        cv2.putText(frame, hint, (8, y), FONT, 0.38, C_GRAY, 1, cv2.LINE_AA)
        y -= 18


def _draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}", (8, 22),
                FONT, 0.45, C_GRAY, 1, cv2.LINE_AA)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(camera_idx: int = 0, predict_every: int = PREDICT_EVERY,
        use_yolo: bool = True, metadata: dict = None):

    engine = load_engine(use_yolo=use_yolo)
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    last_results  = []
    last_models   = []
    last_yolo     = False
    last_ms       = 0
    last_box      = None        # (x1, y1, x2, y2) int pixels
    last_yolo_pn  = None        # part number string from YOLO
    last_yolo_cf  = None        # detection confidence
    no_detect_ctr = 0
    locked        = False
    frame_count   = 0
    fps_time      = time.time()
    fps           = 0.0

    print("\nCamera live. Controls:")
    print("  SPACE  — lock / unlock prediction")
    print("  S      — save snapshot")
    print("  Q/ESC  — quit\n")

    cv2.namedWindow('ARB Bracket Identifier', cv2.WINDOW_NORMAL)

    def _handle_key(key, display):
        nonlocal locked
        if key in (ord('q'), ord('Q'), 27):
            return False
        if key == ord(' '):
            locked = not locked
            if locked and last_results:
                top = last_results[0]
                print(f"\n[LOCKED] {top['part_id']}  {top['confidence_pct']}%  "
                      f"{'AUTO-ACCEPT' if top['auto_accept'] else 'FLAG'}")
        elif key in (ord('s'), ord('S')):
            ts       = time.strftime("%Y%m%d_%H%M%S")
            img_path = SNAPSHOTS_DIR / f"snap_{ts}.jpg"
            cv2.imwrite(str(img_path), display)
            if last_results:
                top = last_results[0]
                (SNAPSHOTS_DIR / f"snap_{ts}.json").write_text(
                    json.dumps({"timestamp": ts, "part_id": top["part_id"],
                                "title": top.get("title"),
                                "confidence": top["confidence_pct"],
                                "auto_accept": top["auto_accept"],
                                "top3": last_results}, indent=2),
                    encoding="utf-8"
                )
                print(f"[SAVED] {img_path.name}  →  {top['part_id']} {top['confidence_pct']}%")
            else:
                print(f"[SAVED] {img_path.name}")
        return True

    # ── YOLO stream path ──────────────────────────────────────────────────────
    if engine.detector.loaded and engine.detector.model is not None:
        stream = engine.detector.model.predict(
            source=camera_idx, stream=True, conf=YOLO_CONF, verbose=False
        )

        for yolo_result in stream:
            frame_bgr = yolo_result.orig_img.copy()
            frame_count += 1

            now = time.time()
            if now - fps_time > 0.5:
                fps      = frame_count / (now - fps_time)
                fps_time = now
                frame_count = 0

            # ── Current frame YOLO detection ──────────────────────────────────
            boxes          = yolo_result.boxes
            cur_box        = None
            cur_pn         = None
            cur_cf         = None
            cur_yolo_scores = {}

            if boxes is not None and len(boxes) > 0:
                best  = int(boxes.conf.argmax())
                xyxy  = boxes.xyxy[best].cpu().numpy()
                cf    = float(boxes.conf[best])
                cls   = int(boxes.cls[best])
                pn    = yolo_result.names[cls]
                cur_box = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))
                cur_pn  = pn
                cur_cf  = cf
                cur_yolo_scores = {pn: cf}

            # Update sticky box state
            if cur_box is not None:
                last_box     = cur_box
                last_yolo_pn = cur_pn
                last_yolo_cf = cur_cf
                no_detect_ctr = 0
            else:
                no_detect_ctr += 1
                if no_detect_ctr > NO_DETECT_TTL:
                    last_box     = None
                    last_yolo_pn = None
                    last_yolo_cf = None

            # ── Full ensemble (every N frames, not when locked) ───────────────
            if not locked and frame_count % predict_every == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                H, W      = frame_rgb.shape[:2]

                if cur_box is not None:
                    x1, y1, x2, y2 = cur_box
                    pw  = (x2 - x1) * CROP_PADDING
                    ph  = (y2 - y1) * CROP_PADDING
                    cx1 = max(0, int(x1 - pw));  cy1 = max(0, int(y1 - ph))
                    cx2 = min(W, int(x2 + pw));  cy2 = min(H, int(y2 + ph))
                    crop_pil = Image.fromarray(frame_rgb[cy1:cy2, cx1:cx2])
                else:
                    crop_pil = Image.fromarray(frame_rgb)

                clip_vec = engine.encoder.encode(crop_pil)
                result   = engine.predict_from_query(
                    cnn_vec     = clip_vec,
                    metadata    = metadata,
                    yolo_scores = cur_yolo_scores if cur_yolo_scores else None,
                )
                result["yolo_detected"] = cur_box is not None
                last_results = result.get("results", [])
                last_models  = result.get("models_used", [])
                last_yolo    = result.get("yolo_detected", False)
                last_ms      = result.get("inference_ms", 0)

            # ── Draw ─────────────────────────────────────────────────────────
            h_orig, w_orig = frame_bgr.shape[:2]
            cam_frame = cv2.resize(frame_bgr, (640, 480))
            canvas = np.zeros((480, 940, 3), dtype=np.uint8)
            canvas[:, :640] = cam_frame

            if last_box and last_yolo_pn:
                sx = 640.0 / w_orig
                sy = 480.0 / h_orig
                bx1 = int(last_box[0] * sx); by1 = int(last_box[1] * sy)
                bx2 = int(last_box[2] * sx); by2 = int(last_box[3] * sy)
                _draw_box(canvas, bx1, by1, bx2, by2, last_yolo_pn, last_yolo_cf or 0.0)
            else:
                cv2.putText(canvas, "full frame", (8, 480 - 50),
                            FONT, 0.38, C_GRAY, 1, cv2.LINE_AA)

            _draw_results_panel(canvas, last_results, last_models,
                                last_yolo, last_ms, locked)
            _draw_fps(canvas, fps)
            _draw_controls(canvas)

            cv2.imshow("ARB Bracket Identifier", canvas)
            cv2.resizeWindow('ARB Bracket Identifier', 940, 480)
            key = cv2.waitKey(1) & 0xFF
            if not _handle_key(key, canvas):
                break

    # ── Fallback: no YOLO, cv2 VideoCapture ───────────────────────────────────
    else:
        cap = cv2.VideoCapture(camera_idx)
        if not cap.isOpened():
            print(f"ERROR: Could not open camera {camera_idx}")
            sys.exit(1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                print("Camera read failed.")
                break

            frame_count += 1
            now = time.time()
            if now - fps_time > 0.5:
                fps      = frame_count / (now - fps_time)
                fps_time = now
                frame_count = 0

            if not locked and frame_count % predict_every == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                clip_vec  = engine.encoder.encode(Image.fromarray(frame_rgb))
                result    = engine.predict_from_query(cnn_vec=clip_vec, metadata=metadata)
                result["yolo_detected"] = False
                last_results = result.get("results", [])
                last_models  = result.get("models_used", [])
                last_yolo    = False
                last_ms      = result.get("inference_ms", 0)

            cam_frame = cv2.resize(frame_bgr, (640, 480))
            canvas = np.zeros((480, 940, 3), dtype=np.uint8)
            canvas[:, :640] = cam_frame
            cv2.putText(canvas, "YOLO not loaded — full frame CLIP mode",
                        (8, 480 - 50), FONT, 0.38, C_GRAY, 1, cv2.LINE_AA)
            _draw_results_panel(canvas, last_results, last_models,
                                last_yolo, last_ms, locked)
            _draw_fps(canvas, fps)
            _draw_controls(canvas)

            cv2.imshow("ARB Bracket Identifier", canvas)
            cv2.resizeWindow('ARB Bracket Identifier', 940, 480)
            key = cv2.waitKey(1) & 0xFF
            if not _handle_key(key, canvas):
                break

        cap.release()

    cv2.destroyAllWindows()
    print("\nCamera closed.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Live camera bracket identification GUI"
    )
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default 0)")
    parser.add_argument("--every",  type=int, default=PREDICT_EVERY,
                        help=f"Run full ensemble every N frames (default {PREDICT_EVERY})")
    parser.add_argument("--no-yolo", action="store_true",
                        help="Disable YOLO detector — CLIP-only mode")
    parser.add_argument("--meta",   type=str, default=None,
                        help='Metadata JSON e.g. \'{"material_code":"9002416B"}\'')
    args = parser.parse_args()

    metadata = None
    if args.meta:
        try:
            import json as _json
            metadata = _json.loads(args.meta)
            print(f"Metadata boost: {metadata}")
        except Exception as e:
            print(f"WARNING: --meta is not valid JSON: {e}")

    run(
        camera_idx    = args.camera,
        predict_every = args.every,
        use_yolo      = not args.no_yolo,
        metadata      = metadata,
    )


if __name__ == "__main__":
    main()
