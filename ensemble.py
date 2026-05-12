"""
ensemble.py — ARB Bracket Identification System
================================================
Inference engine that fuses GNN, CLIP/CNN, and metadata signals.

Ensemble weights:
    GNN      : 0.40
    CNN/CLIP : 0.45
    Metadata : 0.15

Confidence threshold : 0.80  (≥80% → AUTO-ACCEPT, else FLAG FOR HUMAN REVIEW)
Top-K results        : 3

Classes:
    MetadataMatcher    — scores by part_number, material_code, mass, thickness
    FingerprintDB      — cosine similarity lookup for GNN or CNN embeddings
    YOLOBracketDetector — YOLO26 detection and tight crop
    CLIPEncoder        — CLIP ViT-B/32 encoder (falls back to ResNet-18)
    BracketEnsemble    — fuses all signals, returns Top-3 with confidence

Usage:
    from ensemble import BracketEnsemble
    engine = BracketEnsemble(...)
    results = engine.predict_from_image("bracket.jpg", metadata={...})
"""

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

# ── Paths (defaults) ──────────────────────────────────────────────────────────

_HERE            = Path(__file__).parent
MODELS_DIR       = _HERE / "models"
GNN_FP_PATH      = MODELS_DIR / "fingerprints.json"
CLIP_FP_PATH     = MODELS_DIR / "clip_fingerprints.json"
RESNET_CKPT_PATH = MODELS_DIR / "resnet_best.pt"
DB_PATH          = _HERE / "brackets.json"
YOLO_PATH        = MODELS_DIR / "yolo" / "bracket_detector_real" / "weights" / "best.pt"

YOLO_WEIGHT = 0.30
CLIP_WEIGHT = 0.40
GNN_WEIGHT  = 0.15
META_WEIGHT = 0.15
CONF_THRESHOLD = 0.80
TOP_K          = 3
CROP_PADDING   = 0.10   # 10% padding around detected bounding box


# ── MetadataMatcher ───────────────────────────────────────────────────────────

class MetadataMatcher:
    """Scores brackets by metadata similarity to a query."""

    def __init__(self, db_path: Path = DB_PATH):
        if not db_path.exists():
            raise FileNotFoundError(f"brackets.json not found at {db_path}")
        with open(db_path) as f:
            brackets = json.load(f)

        self.index: dict[str, dict] = {b["part_number"]: b for b in brackets}
        self.part_numbers = list(self.index.keys())

    def score(self, query: dict) -> dict[str, float]:
        """
        Score all brackets against *query*.

        Query keys (all optional):
            part_number   : str
            material_code : str
            mass_kg       : float
            thickness_mm  : float

        Returns dict of {part_number: raw_score}.
        """
        scores: dict[str, float] = {}
        qpn  = (query.get("part_number") or "").upper()
        qmat = (query.get("material_code") or "").upper()
        qmass  = query.get("mass_kg")
        qthick = query.get("thickness_mm")

        for pn, b in self.index.items():
            s = 0.0
            if qpn and pn.upper() == qpn:
                s = 1.0   # exact part number → maximum
            else:
                bmat = (b.get("material_code") or "").upper()
                if qmat and bmat == qmat:
                    s += 0.4
                if qmass is not None and b.get("mass_kg") is not None:
                    if abs(b["mass_kg"] - qmass) / (qmass + 1e-9) <= 0.10:
                        s += 0.3
                if qthick is not None and b.get("thickness_mm") is not None:
                    if abs(b["thickness_mm"] - qthick) <= 0.2:
                        s += 0.3
            scores[pn] = s

        # Normalise to [0, 1]
        max_s = max(scores.values()) if scores else 1.0
        if max_s > 0:
            scores = {k: v / max_s for k, v in scores.items()}

        return scores


# ── FingerprintDB ─────────────────────────────────────────────────────────────

class FingerprintDB:
    """Cosine similarity lookup for pre-computed embeddings."""

    def __init__(self, fp_path: Path):
        if not fp_path.exists():
            raise FileNotFoundError(f"Fingerprint file not found: {fp_path}")

        raw = json.loads(fp_path.read_text(encoding="utf-8"))

        # Support both formats:
        #   {"PARTNO": [...], ...}                 (GNN format)
        #   {"encoder": "...", "fingerprints": {}} (CNN format)
        if "fingerprints" in raw and isinstance(raw["fingerprints"], dict):
            fps = raw["fingerprints"]
            self.encoder = raw.get("encoder", "unknown")
        else:
            fps = raw
            self.encoder = "gnn"

        self.part_numbers = list(fps.keys())
        embs = np.array([fps[p] for p in self.part_numbers], dtype=np.float32)

        # L2-normalise all embeddings at load time
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
        self.embeddings = embs / norms   # (N, D)

    def query(self, vec: list[float]) -> dict[str, float]:
        """
        Return cosine similarity scores for all brackets.

        Parameters
        ----------
        vec : query embedding (list or 1-D array)

        Returns
        -------
        dict of {part_number: similarity_score}
        """
        q = np.array(vec, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)
        sims = (self.embeddings @ q).tolist()    # (N,)
        # Map to [0, 1]: cosine similarity is already in [-1, 1]
        # Shift and scale: score = (sim + 1) / 2
        scores = {pn: (s + 1) / 2 for pn, s in zip(self.part_numbers, sims)}
        return scores


# ── YOLOBracketDetector ───────────────────────────────────────────────────────

class YOLOBracketDetector:
    """YOLO26n-based bracket identifier and crop extractor.

    When trained on the multi-class dataset, returns per-class identification
    scores alongside the cropped image region.
    """

    def __init__(self, yolo_path: Optional[Path] = None,
                 class_id_to_pn: Optional[list[str]] = None):
        self.model = None
        self.loaded = False
        self.class_id_to_pn: list[str] = class_id_to_pn or []

        if yolo_path and Path(yolo_path).exists():
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(yolo_path))
                self.loaded = True
                print(f"  YOLO loaded: {yolo_path}  ({len(self.model.names)} classes)")
            except Exception as exc:
                print(f"  WARNING: Could not load YOLO model: {exc}")

    def detect_and_crop(self, image_path: str) -> tuple[Image.Image, bool, dict[str, float]]:
        """
        Run YOLO identification and return a tight crop plus per-class scores.

        Returns
        -------
        (cropped_image, detected: bool, yolo_scores: dict[part_number, score])
            yolo_scores maps each detected part_number to its max detection
            confidence.  Empty dict when YOLO is not loaded or nothing detected.
            If no detection, cropped_image is the full frame.
        """
        img = Image.open(image_path).convert("RGB")
        W, H = img.size

        if not self.loaded or self.model is None:
            return img, False, {}

        try:
            results = self.model(image_path, verbose=False)
            boxes = results[0].boxes

            if boxes is None or len(boxes) == 0:
                return img, False, {}

            # Build per-class score dict from all detections
            yolo_scores: dict[str, float] = {}
            confs_np = boxes.conf.cpu().numpy()
            cls_np   = boxes.cls.cpu().numpy().astype(int)
            for cls_idx, conf in zip(cls_np, confs_np):
                if 0 <= cls_idx < len(self.class_id_to_pn):
                    pn = self.class_id_to_pn[cls_idx]
                    yolo_scores[pn] = max(yolo_scores.get(pn, 0.0), float(conf))

            # Crop around the highest-confidence detection
            best = int(np.argmax(confs_np))
            xyxy = boxes.xyxy[best].cpu().numpy()   # x1, y1, x2, y2
            x1, y1, x2, y2 = xyxy
            pad_x = (x2 - x1) * CROP_PADDING
            pad_y = (y2 - y1) * CROP_PADDING
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(W, x2 + pad_x)
            y2 = min(H, y2 + pad_y)

            crop = img.crop((int(x1), int(y1), int(x2), int(y2)))
            return crop, True, yolo_scores

        except Exception as exc:
            print(f"  YOLO inference error: {exc}")
            return img, False, {}

    def detect_with_scores(self, frame_rgb: np.ndarray) -> tuple:
        """
        Run YOLO on an RGB numpy frame (live camera path — no temp file).

        Uses model.names for class-index → part-number mapping.
        Applies filters: conf < 0.01 and box covering > 95% of frame are rejected.
        Class scores are softmax-normalised over all valid detections.
        If all detections are filtered out, the best raw detection is returned
        with low_confidence=True so callers are never left empty-handed.

        Returns
        -------
        (box_xyxy, box_conf, class_scores, low_confidence)
            box_xyxy       : (4,) float array [x1,y1,x2,y2] of best box, or None
            box_conf       : float confidence of best box, or None
            class_scores   : dict {part_number: softmax_prob}  — empty on failure
            low_confidence : True when the result bypassed all filters
        """
        if not self.loaded or self.model is None:
            return None, None, {}, False

        try:
            results  = self.model(frame_rgb, verbose=False)
            boxes    = results[0].boxes

            if boxes is None or len(boxes) == 0:
                print("  [YOLO RAW] 0 detections found")
                return None, None, {}, False

            H, W       = frame_rgb.shape[:2]
            frame_area = H * W
            names      = self.model.names   # {class_id: part_number_str}

            confs_np = boxes.conf.cpu().numpy()
            cls_np   = boxes.cls.cpu().numpy().astype(int)
            xyxy_np  = boxes.xyxy.cpu().numpy()

            print(f"  [YOLO RAW] {len(confs_np)} detections found")

            raw_scores: dict[str, float] = {}
            valid: list[tuple[float, np.ndarray]] = []
            # Keep all raw detections for fallback, even if filters reject them
            all_raw: list[tuple[float, np.ndarray, str]] = []

            for cls_idx, conf, xyxy in zip(cls_np, confs_np, xyxy_np):
                conf = float(conf)
                bx1, by1, bx2, by2 = xyxy
                area_frac = (bx2 - bx1) * (by2 - by1) / (frame_area + 1e-6)
                pn = str(names.get(int(cls_idx), ""))
                print(f"  [YOLO] class={names.get(int(cls_idx), cls_idx)}"
                      f"  conf={conf:.3f}  area={area_frac:.0%}")
                all_raw.append((conf, xyxy, pn))

                if conf < 0.01:
                    continue
                if area_frac > 0.95:
                    print(f"  [YOLO] box too large ({area_frac:.0%}) — skipping")
                    continue
                if pn:
                    raw_scores[pn] = max(raw_scores.get(pn, 0.0), conf)
                valid.append((conf, xyxy))

            print(f"  [YOLO] {len(valid)} detections passed filters")

            # If filters killed everything, fall back to the single best raw detection
            if not valid:
                if not all_raw:
                    return None, None, {}, False
                all_raw.sort(key=lambda t: t[0], reverse=True)
                fb_conf, fb_xyxy, fb_pn = all_raw[0]
                fb_scores = {fb_pn: 1.0} if fb_pn else {}
                print(f"  [YOLO] fallback to best raw: {fb_pn}  conf={fb_conf:.3f}")
                return fb_xyxy, fb_conf, fb_scores, True

            # Softmax over raw detection scores
            vals = np.array(list(raw_scores.values()), dtype=np.float32)
            vals = vals - vals.max()
            exp  = np.exp(vals)
            exp /= exp.sum() + 1e-12
            class_scores = dict(zip(raw_scores.keys(), exp.tolist()))

            # Best box by confidence
            valid.sort(key=lambda t: t[0], reverse=True)
            best_conf, best_xyxy = valid[0]
            return best_xyxy, best_conf, class_scores, False

        except Exception as exc:
            print(f"  YOLO inference error: {exc}")
            return None, None, {}, False


# ── CLIPEncoder ───────────────────────────────────────────────────────────────

class CLIPEncoder:
    """Encodes PIL images to embeddings using CLIP ViT-B/32 or ResNet-18."""

    def __init__(self, resnet_ckpt_path: Optional[Path] = None, num_classes: int = 100):
        self.mode = "none"
        self._model = None
        self._preprocess = None

        try:
            import torch
            import open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="openai"
            )
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device).eval()
            self._model     = model
            self._preprocess = preprocess
            self._device    = device
            self._torch     = torch
            self.mode       = "clip"
            print(f"  CLIPEncoder: CLIP ViT-B/32 loaded  (device={device})")
        except ImportError:
            print("  CLIPEncoder: open_clip not available, falling back to ResNet-18")
            self._load_resnet(resnet_ckpt_path, num_classes)

    def _load_resnet(self, ckpt_path: Optional[Path], num_classes: int):
        try:
            import torch
            import torch.nn as nn
            from torchvision import models, transforms

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = models.resnet18(weights=None)
            model.fc = nn.Identity()   # strip classifier

            if ckpt_path and Path(ckpt_path).exists():
                state = torch.load(ckpt_path, map_location=device)
                # Remove FC keys if saved with classifier
                state = {k: v for k, v in state.items() if not k.startswith("fc.")}
                model.load_state_dict(state, strict=False)
                print(f"  CLIPEncoder: ResNet-18 loaded from {ckpt_path}")
            else:
                print("  CLIPEncoder: ResNet-18 (random weights — run vision_encoder.py first)")

            model = model.to(device).eval()
            self._model = model
            self._device = device
            self._torch  = torch
            self._preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            self.mode = "resnet"
        except ImportError:
            print("  CLIPEncoder: Neither CLIP nor torchvision available — no visual encoding")

    def encode(self, pil_image: Image.Image) -> Optional[list[float]]:
        """Return embedding list for *pil_image*, or None on failure."""
        if self._model is None or self.mode == "none":
            return None

        torch = self._torch
        img = pil_image.convert("RGB")

        try:
            with torch.no_grad():
                if self.mode == "clip":
                    tensor = self._preprocess(img).unsqueeze(0).to(self._device)
                    emb = self._model.encode_image(tensor)
                else:
                    tensor = self._preprocess(img).unsqueeze(0).to(self._device)
                    emb = self._model(tensor)

                emb = emb.squeeze(0).cpu().float().numpy()
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                return emb.tolist()
        except Exception as exc:
            print(f"  Encode error: {exc}")
            return None


# ── BracketEnsemble ───────────────────────────────────────────────────────────

class BracketEnsemble:
    """
    Fuses GNN, CNN/CLIP, and Metadata signals into a ranked prediction.

    Parameters
    ----------
    gnn_fp_path      : Path to GNN fingerprints.json
    clip_fp_path     : Path to CLIP clip_fingerprints.json
    resnet_ckpt_path : Path to ResNet-18 checkpoint (fallback only)
    db_path          : Path to brackets.json
    yolo_path        : Path to YOLO26 best.pt weights
    """

    def __init__(
        self,
        gnn_fp_path:     Optional[Path] = GNN_FP_PATH,
        clip_fp_path:    Optional[Path] = CLIP_FP_PATH,
        resnet_ckpt_path: Optional[Path] = RESNET_CKPT_PATH,
        db_path:          Path = DB_PATH,
        yolo_path:        Optional[Path] = YOLO_PATH,
    ):
        # ── Load database ─────────────────────────────────────────────────────
        with open(db_path) as f:
            brackets = json.load(f)
        self.brackets     = {b["part_number"]: b for b in brackets}
        self.part_numbers = list(self.brackets.keys())

        # ── GNN fingerprints ─────────────────────────────────────────────────
        self.gnn_db: Optional[FingerprintDB] = None
        if gnn_fp_path and Path(gnn_fp_path).exists():
            try:
                self.gnn_db = FingerprintDB(gnn_fp_path)
                print(f"  GNN fingerprints: {len(self.gnn_db.part_numbers)} brackets")
            except Exception as exc:
                print(f"  WARNING: GNN fingerprints: {exc}")

        # ── CLIP fingerprints ─────────────────────────────────────────────────
        self.clip_db: Optional[FingerprintDB] = None
        if clip_fp_path and Path(clip_fp_path).exists():
            try:
                self.clip_db = FingerprintDB(clip_fp_path)
                print(f"  CLIP fingerprints: {len(self.clip_db.part_numbers)} brackets ({self.clip_db.encoder})")
            except Exception as exc:
                print(f"  WARNING: CLIP fingerprints: {exc}")

        # ── Metadata matcher ─────────────────────────────────────────────────
        self.meta_matcher = MetadataMatcher(db_path)

        # ── YOLO identifier — build class_label-ordered part number list ────
        # Only include brackets with a valid class_label (≥ 0); -1 means no STL.
        brackets_by_label = sorted(
            [b for b in brackets if b.get("class_label", -1) >= 0],
            key=lambda b: b["class_label"],
        )
        self.class_id_to_pn = [b["part_number"] for b in brackets_by_label]
        self.detector = YOLOBracketDetector(yolo_path, class_id_to_pn=self.class_id_to_pn)

        # ── CLIP / ResNet encoder ─────────────────────────────────────────────
        num_classes = len(self.part_numbers)
        self.encoder = CLIPEncoder(resnet_ckpt_path=resnet_ckpt_path, num_classes=num_classes)

    # ── Fusion helpers ────────────────────────────────────────────────────────

    def _softmax(self, scores: dict[str, float]) -> dict[str, float]:
        import math
        if not scores:
            return {}
        vals = np.array(list(scores.values()), dtype=float)
        vals = vals - vals.max()   # numerical stability
        exp  = np.exp(vals)
        exp  = exp / (exp.sum() + 1e-12)
        return {pn: float(e) for pn, e in zip(scores.keys(), exp)}

    def _fuse(
        self,
        gnn_scores:  Optional[dict[str, float]],
        clip_scores: Optional[dict[str, float]],
        meta_scores: Optional[dict[str, float]],
        yolo_scores: Optional[dict[str, float]] = None,
    ) -> dict[str, float]:
        """
        Weighted average of softmax distributions.
        Redistributes weight proportionally when a model is absent.
        Weights: YOLO=0.30, CLIP=0.40, GNN=0.15, Metadata=0.15.
        """
        available: list[tuple[dict, float]] = []
        if clip_scores:
            available.append((self._softmax(clip_scores), CLIP_WEIGHT))
        if gnn_scores:
            available.append((self._softmax(gnn_scores), GNN_WEIGHT))
        if meta_scores:
            available.append((self._softmax(meta_scores), META_WEIGHT))
        if yolo_scores:
            available.append((self._softmax(yolo_scores), YOLO_WEIGHT))

        if not available:
            return {pn: 1.0 / len(self.part_numbers) for pn in self.part_numbers}

        total_weight = sum(w for _, w in available)
        fused: dict[str, float] = {}

        for pn in self.part_numbers:
            score = sum(d.get(pn, 0.0) * w for d, w in available) / total_weight
            fused[pn] = score

        return fused

    def _top_k(self, fused: dict[str, float]) -> list[dict]:
        sorted_pns = sorted(fused, key=lambda p: fused[p], reverse=True)[:TOP_K]
        results = []
        for rank, pn in enumerate(sorted_pns, 1):
            conf = fused[pn]
            b    = self.brackets.get(pn, {})
            results.append({
                "rank":           rank,
                "part_id":        pn,
                "title":          b.get("title", ""),
                "confidence":     conf,
                "confidence_pct": round(conf * 100, 1),
                "auto_accept":    conf >= CONF_THRESHOLD,
            })
        return results

    # ── Public predict methods ────────────────────────────────────────────────

    def predict_from_query(
        self,
        gnn_vec:     Optional[list[float]] = None,
        cnn_vec:     Optional[list[float]] = None,
        metadata:    Optional[dict] = None,
        yolo_scores: Optional[dict[str, float]] = None,
    ) -> dict:
        """
        Fuse pre-computed vectors, YOLO class scores, and metadata.

        Returns
        -------
        dict with: results (list), models_used (list), needs_human_review (bool)
        """
        gnn_scores  = self.gnn_db.query(gnn_vec)   if (gnn_vec  and self.gnn_db)  else None
        clip_scores = self.clip_db.query(cnn_vec)  if (cnn_vec  and self.clip_db) else None
        meta_scores = self.meta_matcher.score(metadata) if metadata else None

        models_used = []
        if clip_scores:
            models_used.append(self.encoder.mode.upper() if self.encoder else "CLIP")
        if gnn_scores:
            models_used.append("GNN")
        if meta_scores:
            models_used.append("Metadata")
        if yolo_scores:
            models_used.append("YOLO26")

        fused   = self._fuse(gnn_scores, clip_scores, meta_scores, yolo_scores)
        results = self._top_k(fused)
        top_conf = results[0]["confidence"] if results else 0.0

        return {
            "results":           results,
            "models_used":       models_used,
            "needs_human_review": top_conf < CONF_THRESHOLD,
            "top_confidence":    round(top_conf * 100, 1),
        }

    def predict_from_image(
        self,
        image_path: str,
        metadata: Optional[dict] = None,
    ) -> dict:
        """
        Full pipeline: detect bracket → encode image → fuse → rank.

        Uses detect_with_scores() (numpy path) so the same detection logic and
        confidence threshold applies for both live camera and static images.

        Returns
        -------
        dict with: results, models_used, needs_human_review, yolo_detected,
                   inference_ms
        """
        t0 = time.time()

        # ── Load image as RGB numpy array ────────────────────────────────────
        # PIL .convert("RGB") handles RGBA, palette, greyscale, and any other
        # mode. np.array of a PIL RGB image is always H×W×3 uint8 in RGB order.
        # OpenCV is deliberately NOT used here — cv2.imread gives BGR.
        pil_img   = Image.open(image_path).convert("RGB")
        orig_W, orig_H = pil_img.size   # PIL size is (W, H)

        # ── Resize for YOLO if image exceeds 1280px on either side ───────────
        MAX_SIDE = 1280
        longest  = max(orig_H, orig_W)
        if longest > MAX_SIDE:
            scale     = MAX_SIDE / longest
            det_W     = int(orig_W * scale)
            det_H     = int(orig_H * scale)
            pil_det   = pil_img.resize((det_W, det_H), Image.LANCZOS)
            frame_np  = np.array(pil_det, dtype=np.uint8)
            print(f"  [predict_from_image] original={orig_H}x{orig_W}"
                  f"  resized={det_H}x{det_W}")
        else:
            scale    = 1.0
            frame_np = np.array(pil_img, dtype=np.uint8)
            print(f"  [predict_from_image] original={orig_H}x{orig_W}  resized=none")

        # ── YOLO detection + per-class scores ─────────────────────────────────
        box_xyxy, _box_conf, yolo_scores, _low_conf = self.detector.detect_with_scores(frame_np)
        yolo_detected = box_xyxy is not None

        # ── Crop original PIL image using box coords scaled back to full size ──
        if yolo_detected:
            # box_xyxy is in resized-image space; convert back to original pixels
            x1, y1, x2, y2 = box_xyxy
            x1 = x1 / scale;  y1 = y1 / scale
            x2 = x2 / scale;  y2 = y2 / scale
            pw = (x2 - x1) * CROP_PADDING
            ph = (y2 - y1) * CROP_PADDING
            x1 = max(0,      int(x1 - pw));  y1 = max(0,      int(y1 - ph))
            x2 = min(orig_W, int(x2 + pw));  y2 = min(orig_H, int(y2 + ph))
            crop = pil_img.crop((x1, y1, x2, y2))
        else:
            crop = pil_img

        # ── Visual encoding ───────────────────────────────────────────────────
        cnn_vec = self.encoder.encode(crop)

        prediction = self.predict_from_query(
            gnn_vec=None,
            cnn_vec=cnn_vec,
            metadata=metadata,
            yolo_scores=yolo_scores if yolo_scores else None,
        )
        prediction["yolo_detected"] = yolo_detected
        prediction["inference_ms"]  = round((time.time() - t0) * 1000, 1)

        if not prediction["models_used"] and self.encoder.mode != "none":
            label = "CLIP" if self.encoder.mode == "clip" else "CNN"
            if label not in prediction["models_used"]:
                prediction["models_used"].insert(0, label)

        return prediction
