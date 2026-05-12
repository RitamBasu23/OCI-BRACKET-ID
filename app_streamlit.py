"""
app_streamlit.py — ARB Bracket Identification System
=====================================================
Streamlit web app for phone-based bracket identification.
Delegates all inference to the FastAPI backend (fastapi_app.py).

Launch order:
    1. uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
    2. streamlit run app_streamlit.py
    3. cloudflared tunnel --url http://localhost:8501

Phone access via cloudflared (HTTPS — camera works on all mobile browsers):
    1. Run steps 1-3 above
    2. Copy the https URL cloudflared prints
    3. set TUNNEL_URL=https://your-url.trycloudflare.com
    4. Restart: streamlit run app_streamlit.py
    5. Open the HTTPS URL on your phone
"""

import functools
import html
import http.server
import io
import json
import os
import socket
import threading
from pathlib import Path

import requests
import streamlit as st
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ── Paths ──────────────────────────────────────────────────────────────────────

BASE_DIR      = Path(__file__).parent
DB_PATH       = BASE_DIR / "brackets.json"
GNN_FP_PATH   = BASE_DIR / "models" / "fingerprints.json"
CLIP_FP_PATH  = BASE_DIR / "models" / "clip_fingerprints.json"
YOLO_PATH     = BASE_DIR / "runs" / "detect" / "train_final-2" / "weights" / "best.pt"

FASTAPI_URL   = "http://localhost:8000"


# ── Local network URL detection ───────────────────────────────────────────────

def _get_local_url(port: int = 8501) -> str:
    """Return http://<LAN IP>:<port> for this machine."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
    except Exception:
        local_ip = socket.gethostbyname(socket.gethostname())
    return f"http://{local_ip}:{port}"


_LOCAL_URL: str = _get_local_url()

# ── PDF file server ───────────────────────────────────────────────────────────

FILE_SERVER_PORT = 8502


@st.cache_resource
def _start_pdf_server() -> None:
    """Start a background HTTP file server on port 8502 serving the project root."""
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler,
        directory=str(BASE_DIR),
    )
    try:
        srv = http.server.HTTPServer(("", FILE_SERVER_PORT), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"[pdf-server] Serving {BASE_DIR} on :{FILE_SERVER_PORT}")
    except OSError:
        print(f"[pdf-server] Port {FILE_SERVER_PORT} already in use — skipping")


@st.cache_data
def _build_pdf_lookup() -> dict:
    """Return {part_number: PDF URL} using the machine's LAN IP."""
    if not DB_PATH.exists():
        return {}
    with open(DB_PATH) as f:
        brackets = json.load(f)
    base_url = _get_local_url(FILE_SERVER_PORT)
    lookup: dict = {}
    for b in brackets:
        pn  = b.get("part_number")
        pdf = b.get("pdf_path")
        if not pn or not pdf:
            continue
        try:
            rel = Path(pdf).relative_to(BASE_DIR)
            lookup[pn] = f"{base_url}/{rel.as_posix()}"
        except ValueError:
            pass
    return lookup


def _make_qr_image(url: str):
    """Return a PIL Image of the QR code for *url*, or None if qrcode is missing."""
    try:
        import qrcode as _qrcode
        qr = _qrcode.QRCode(border=2)
        qr.add_data(url)
        qr.make(fit=True)
        return qr.make_image(fill_color="black", back_color="white").convert("RGB")
    except ImportError:
        return None
    except Exception:
        return None


def generate_qr_image(url: str):
    """Return a BytesIO PNG buffer of the QR code for *url*, or None if qrcode is missing."""
    try:
        import qrcode
        from io import BytesIO
        qr = qrcode.QRCode(box_size=4, border=2)
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        buf = BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return buf
    except ImportError:
        return None
    except Exception:
        return None


# ── Localtunnel terminal QR (optional — set TUNNEL_URL env var to activate) ───

tunnel_url: str | None = os.environ.get("TUNNEL_URL") or None

if tunnel_url:
    print(f"[tunnel] HTTPS URL: {tunnel_url}")


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ARB Bracket ID",
    page_icon="🔩",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ── Sidebar: pipeline status ──────────────────────────────────────────────────

def _sidebar_status():
    with st.sidebar:
        st.title("🔩 ARB Bracket ID")
        st.subheader("Pipeline Status")

        # Brackets in DB
        n_brackets = 0
        if DB_PATH.exists():
            with open(DB_PATH) as f:
                n_brackets = len(json.load(f))

        # GNN fingerprints
        if GNN_FP_PATH.exists():
            fp = json.loads(GNN_FP_PATH.read_text())
            n_gnn = len(fp) if isinstance(fp, dict) and "fingerprints" not in fp else len(fp.get("fingerprints", fp))
            st.success(f"✅ GNN Fingerprints ({n_gnn} brackets)")
        else:
            st.error("❌ GNN Fingerprints (run train_gnn)")

        # CLIP fingerprints
        if CLIP_FP_PATH.exists():
            raw = json.loads(CLIP_FP_PATH.read_text())
            fps = raw.get("fingerprints", raw) if isinstance(raw, dict) else raw
            encoder = raw.get("encoder", "CLIP") if isinstance(raw, dict) and "encoder" in raw else "CLIP"
            renders_dir = BASE_DIR / "data" / "renders"
            n_images = sum(1 for _ in renders_dir.glob("**/*.png")) if renders_dir.exists() else 0
            st.success(f"✅ {encoder.upper()} Encoder ({len(fps)} brackets, {n_images} images)")
        else:
            st.error("❌ CLIP Encoder (run: python run_pipeline.py gen_clip_fp)")

        # YOLO
        if YOLO_PATH.exists():
            st.success("✅ YOLO26 Detector")
        else:
            st.warning("⚠️ YOLO26 Detector (not trained)")

        # Blender renders
        blender_img_dir = BASE_DIR / "data" / "blender_renders" / "images" / "train"
        if blender_img_dir.exists():
            n_blender = sum(1 for _ in blender_img_dir.glob("*.jpg"))
            st.success(f"✅ Blender Renders ({n_blender} images)")
        else:
            st.info("⬜ Blender Renders (not generated yet)")

        st.divider()
        st.metric("Brackets in DB", n_brackets)

        # FastAPI backend health
        try:
            r = requests.get(f"{FASTAPI_URL}/health", timeout=2)
            if r.status_code == 200:
                st.success("🟢 FastAPI Backend: ONLINE")
            else:
                st.warning("⚠️ FastAPI Backend: unhealthy")
        except Exception:
            st.error("🔴 FastAPI Backend: OFFLINE")

        st.divider()
        st.subheader("📱 Mobile Access")

        if tunnel_url:
            buf = generate_qr_image(tunnel_url)
            if buf is not None:
                st.image(buf, caption=tunnel_url, use_container_width=True)
            st.success("HTTPS tunnel active — camera works on mobile")
        else:
            qr_img = _make_qr_image(_LOCAL_URL)
            if qr_img is not None:
                st.image(qr_img, use_container_width=True)
            st.code(_LOCAL_URL, language=None)
            st.caption("Connect your phone to the same WiFi and scan")
            st.info(
                "Run in a second terminal:\n\n"
                "    cloudflared tunnel --url http://localhost:8501\n\n"
                "Then restart with:\n\n"
                "    set TUNNEL_URL=https://your-url.trycloudflare.com\n"
                "    streamlit run app_streamlit.py"
            )


# ── Main app ──────────────────────────────────────────────────────────────────

def main():
    _sidebar_status()

    # Header
    col_title, col_status = st.columns([4, 1])
    with col_title:
        st.title("ARB Bracket Identification System")
    with col_status:
        st.markdown(
            '<div style="margin-top:20px;padding:6px 12px;background:#22c55e;'
            'color:white;border-radius:8px;font-weight:bold;text-align:center;">ONLINE</div>',
            unsafe_allow_html=True,
        )

    # ── Model chips from FastAPI /status ──────────────────────────────────────
    try:
        _status = requests.get(f"{FASTAPI_URL}/status", timeout=3).json()
        chips = []
        enc_mode = _status.get("encoder_mode", "none")
        if enc_mode and enc_mode != "none":
            label = "CLIP" if enc_mode == "clip" else "ResNet-18"
            chips.append(f"🟢 {label}")
        if _status.get("yolo_loaded"):
            chips.append("🟢 YOLO26 (ID + Detect)")
        chips.append("🔵 METADATA")
        if _status.get("gnn_loaded"):
            chips.append("🟢 GNN")
        st.markdown("  |  ".join(chips))
    except Exception:
        st.error(
            "⚠️ FastAPI backend is not reachable. Start it first:\n\n"
            "    uvicorn fastapi_app:app --host 0.0.0.0 --port 8000"
        )
        return

    st.divider()

    # ── Metadata expander ─────────────────────────────────────────────────────
    with st.expander("⚡ Boost with metadata — activates GNN + Metadata matcher", expanded=False):
        st.caption(
            "Filling these fields activates the GNN fingerprint lookup and Metadata matcher, "
            "significantly boosting identification accuracy."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            mat = st.text_input("Material Code", placeholder="e.g. 9002416B")
        with c2:
            thick = st.number_input("Thickness mm", min_value=0.0, max_value=20.0,
                                    step=0.1, value=0.0)
        with c3:
            mass = st.number_input("Mass kg", min_value=0.0, max_value=50.0,
                                   step=0.01, value=0.0)

    # Track whether any metadata was provided (for the tip at the end)
    metadata_provided = bool(mat) or thick > 0 or mass > 0

    # ── Image input ───────────────────────────────────────────────────────────
    tab_camera, tab_upload = st.tabs(["📷 Camera", "📁 Upload"])

    image_bytes = None

    with tab_camera:
        cam_img = st.camera_input("Point camera at bracket and capture", key='camera_input_1')
        if cam_img:
            image_bytes = cam_img.getvalue()

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a bracket photo", type=["jpg", "jpeg", "png", "bmp", "webp"]
        )
        if uploaded:
            image_bytes = uploaded.getvalue()

    # ── Run inference via FastAPI ─────────────────────────────────────────────
    if image_bytes:
        result = None
        try:
            with st.spinner("Identifying bracket …"):
                response = requests.post(
                    f"{FASTAPI_URL}/identify",
                    files={"image": ("bracket.jpg", image_bytes, "image/jpeg")},
                    data={"material_code": mat, "thickness_mm": thick, "mass_kg": mass},
                    timeout=30,
                )
                response.raise_for_status()
                result = response.json()
        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot reach FastAPI backend. Start it with:\n\n"
                "    uvicorn fastapi_app:app --host 0.0.0.0 --port 8000"
            )
            st.stop()
        except requests.exceptions.Timeout:
            st.warning("⏱ Request timed out (>30 s). Try again with better lighting or move the camera closer.")
            st.stop()
        except Exception as e:
            st.error(f"Identification failed: {e}")
            st.stop()

        if result is None:
            st.warning("Could not identify bracket. Try again with better lighting or move the camera closer.")
            st.stop()

        results       = result.get("results", [])
        models_used   = result.get("models_used", [])
        yolo_detected = result.get("yolo_detected", False)
        inference_ms  = result.get("inference_ms", 0)
        needs_review  = result.get("needs_human_review", True)
        top_conf      = result.get("top_confidence", 0)

        if not results:
            st.error("No results returned — check that fingerprint files exist.")
            return

        top = results[0]

        # ── Decision banner ───────────────────────────────────────────────────
        if top["auto_accept"]:
            st.success(f"✅ AUTO-ACCEPT  —  {top['confidence_pct']}% confidence")
        else:
            st.warning(f"⚠️ FLAGGED FOR REVIEW  —  {top['confidence_pct']}% confidence")

        # ── Top result display ────────────────────────────────────────────────
        st.markdown(
            f"<div style='font-family:monospace;font-size:2rem;font-weight:bold;"
            f"letter-spacing:0.1em;margin:12px 0 4px;'>{top['part_id']}</div>",
            unsafe_allow_html=True,
        )
        if top.get("title"):
            st.markdown(f"*{top['title']}*")

        # Confidence bar
        st.progress(top["confidence"], text=f"{top['confidence_pct']}% confidence")
        st.metric("Confidence", f"{top['confidence_pct']}%")

        # ── Models + YOLO status row ──────────────────────────────────────────
        col_models, col_yolo = st.columns(2)
        with col_models:
            st.info(f"**Models used:** {', '.join(models_used) if models_used else 'None'}")
        with col_yolo:
            if yolo_detected:
                st.success("YOLO26: bracket detected ✓")
            else:
                st.caption("YOLO26: not detected (using full frame)")

        # ── Top-3 table ───────────────────────────────────────────────────────
        st.subheader("Top 3 Candidates")
        _start_pdf_server()
        pdf_lookup = _build_pdf_lookup()

        rows_html = ""
        for r in results:
            part_id = r["part_id"]
            pdf_url = pdf_lookup.get(part_id)
            if pdf_url:
                part_cell = (
                    f'<a href="{pdf_url}" target="_blank" '
                    f'style="font-family:monospace;font-weight:bold;text-decoration:none;">'
                    f'📄 {html.escape(part_id)}</a>'
                )
            else:
                part_cell = f'<span style="font-family:monospace;">{html.escape(part_id)}</span>'
            dec_color = "#22c55e" if r["auto_accept"] else "#f59e0b"
            dec_text  = "✓ Accept" if r["auto_accept"] else "⚠ Review"
            rows_html += (
                f'<tr>'
                f'<td style="padding:8px 12px;text-align:center;border-bottom:1px solid #334155;">'
                f'{r["rank"]}</td>'
                f'<td style="padding:8px 12px;border-bottom:1px solid #334155;">{part_cell}</td>'
                f'<td style="padding:8px 12px;color:#94a3b8;border-bottom:1px solid #334155;">'
                f'{html.escape(r.get("title", ""))}</td>'
                f'<td style="padding:8px 12px;text-align:center;font-weight:bold;'
                f'border-bottom:1px solid #334155;">{r["confidence_pct"]}%</td>'
                f'<td style="padding:8px 12px;text-align:center;font-weight:bold;'
                f'color:{dec_color};border-bottom:1px solid #334155;">{dec_text}</td>'
                f'</tr>'
            )

        table_html = (
            '<table style="width:100%;border-collapse:collapse;font-size:0.9rem;">'
            '<thead><tr style="background:#1e293b;color:#f1f5f9;">'
            '<th style="padding:8px 12px;text-align:center;">Rank</th>'
            '<th style="padding:8px 12px;text-align:left;">Part ID</th>'
            '<th style="padding:8px 12px;text-align:left;">Title</th>'
            '<th style="padding:8px 12px;text-align:center;">Confidence</th>'
            '<th style="padding:8px 12px;text-align:center;">Decision</th>'
            '</tr></thead>'
            f'<tbody>{rows_html}</tbody>'
            '</table>'
        )
        st.markdown(table_html, unsafe_allow_html=True)
        st.caption("Click Part ID to open engineering drawing PDF")

        # ── Human review notice ───────────────────────────────────────────────
        if needs_review:
            st.warning(
                f"⚠️ FLAGGED FOR HUMAN REVIEW\n\n"
                f"Top confidence {top_conf}% is below the 80% auto-accept threshold.\n"
                f"Please verify the bracket identity manually."
            )

        st.caption(f"Inference time: {inference_ms} ms")

        # ── Metadata tip ──────────────────────────────────────────────────────
        if not metadata_provided and needs_review:
            st.info(
                "💡 Tip: Expand the metadata panel above and fill in Material Code, "
                "Thickness, or Mass to activate GNN + Metadata matching for better accuracy."
            )


if __name__ == "__main__":
    main()
