# ARB Bracket Identification System — Setup Guide

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.12 | Use `python --version` to verify |
| NVIDIA GPU | Any CUDA-capable | GTX 1060+ recommended |
| CUDA Toolkit | 12.1 | Match to torch wheel below |
| Git | Any | To clone repo |

---

## Step 1 — Create a Virtual Environment

```bash
# Navigate to project folder
cd arb_pipeline

# Create the venv
python -m venv .venv
```

### ⚠️ Windows: Verify the correct pip path

A common Windows mistake is running the system pip instead of the venv pip after activation.

After activating the venv, check which pip you are using:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
where pip
# Should show: C:\...\arb_pipeline\.venv\Scripts\pip.exe
# If it shows C:\Users\...\AppData\... that is the WRONG pip — your venv did not activate correctly.

# Windows (CMD)
.venv\Scripts\activate.bat
where pip
```

```bash
# macOS / Linux
source .venv/bin/activate
which pip
# Should show: /path/to/arb_pipeline/.venv/bin/pip
```

If the path is wrong, try:
```bash
# Windows PowerShell — allow scripts to run
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.venv\Scripts\Activate.ps1
```

---

## Step 2 — Install PyTorch with CUDA 12.1

This MUST be done before anything else.

```bash
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

Verify CUDA is available:
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

Expected output: `CUDA: True | Device: NVIDIA GeForce ...`

If you see `CUDA: False`, see the **Troubleshooting** section at the bottom.

---

## Step 3 — Install torch-geometric

torch-geometric must be installed AFTER torch:

```bash
pip install torch-geometric
```

---

## Step 4 — Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 5 — Place ARB Files

Create the `arb_files/` folder in the project root and place bracket files inside:

```
arb_pipeline/
└── arb_files/
    ├── 3750554L.STEP
    ├── 3750554L.stl
    ├── 3750554L.pdf
    ├── 3750554R.STEP
    ├── 3750554R.stl
    ├── 3750554R.pdf
    ├── 4601064.STEP
    ├── 4601064.stl
    ├── 4601064.pdf
    └── ... (all bracket files)
```

File naming must match the part number exactly (case-insensitive for the extension).
Multi-part assemblies can have multiple STL files; the pipeline selects the correct structural one automatically.

---

## Step 6 — Update DATA_DIR

Open `database_builder.py` and set `DATA_DIR` to your `arb_files/` folder path:

```python
# database_builder.py — line ~20
DATA_DIR = Path(r"C:\Users\YourName\arb_pipeline\arb_files")   # Windows example
DATA_DIR = Path("/home/user/arb_pipeline/arb_files")            # Linux/macOS example
```

---

## Step 7 — Run the Pipeline

### Run all stages at once:
```bash
python run_pipeline.py all
```

### Run individual stages:

```bash
# 1. Build the bracket database (brackets.json)
python run_pipeline.py build_db

# 2. Render bracket STL images (generates training data for YOLO + CLIP)
python run_pipeline.py render

# 3. Generate YOLO annotations and dataset.yaml
python run_pipeline.py gen_yolo

# 4. Encode all renders with pretrained CLIP ViT-B/32 → clip_fingerprints.json
python run_pipeline.py gen_clip_fp

# 5. Train the GNN on STEP topology graphs
python run_pipeline.py train_gnn

# 6. Generate metrics report
python run_pipeline.py metrics
```

---

## Step 8 — Train YOLO26

After running `gen_yolo`, train the bracket detector:

```bash
yolo train data=data/renders/yolo/dataset.yaml model=yolo26s.pt epochs=100 imgsz=640
```

The trained weights will be saved to `runs/detect/train/weights/best.pt`.

Copy them to the expected location:
```bash
mkdir -p models/yolo/bracket_detector_real/weights
cp runs/detect/train/weights/best.pt models/yolo/bracket_detector_real/weights/best.pt
```

---

## Step 9 — Launch the Web App

```bash
streamlit run app_streamlit.py
```

The terminal will show two URLs:

```
  Local URL:    http://localhost:8501
  Network URL:  http://192.168.1.42:8501
```

### Open on your phone

1. Ensure your phone and the PC are on the **same Wi-Fi network**.
2. Open the **Network URL** (e.g. `http://192.168.1.42:8501`) in your phone browser.
3. Use the Camera tab to photograph a bracket for instant identification.

---

## Step 10 — Run a Prediction

```bash
# Via run_pipeline.py
python run_pipeline.py predict --image path/to/bracket.jpg

# With metadata to boost accuracy
python run_pipeline.py predict --image path/to/bracket.jpg --meta '{"material_code":"9002416B","thickness_mm":1.6,"mass_kg":0.185}'

# Via standalone script (edit IMAGE_PATH and METADATA at the top of the file)
python predict_meta.py
```

---

## Adding New Brackets

1. Add the new bracket's STEP, STL, and PDF files to `arb_files/`.
2. If it is an L/R pair, add both entries to `CATALOGUE` in `database_builder.py`.
3. Re-run the full pipeline:
   ```bash
   python run_pipeline.py all
   ```
4. Re-train YOLO if new renders were generated.
5. Re-launch the Streamlit app.

---

## Troubleshooting

### ❌ CUDA: False after installing torch

- Confirm your GPU is NVIDIA (not AMD or Intel integrated).
- Confirm CUDA Toolkit 12.1 is installed: `nvcc --version`
- Reinstall torch with the exact command in Step 2, making sure you are using the **venv pip** (Step 1).
- Reboot after CUDA toolkit installation.

### ❌ CLIP fingerprints not found / brackets.json not found

- You have not run those stages yet:
  ```
  python run_pipeline.py build_db
  python run_pipeline.py gen_clip_fp
  ```
- Check that `DATA_DIR` in `database_builder.py` points to a folder that actually contains STEP/STL/PDF files.

### ❌ YOLO detected: False

- The YOLO model has not been trained yet. Run Step 8.
- The weights file is not at `models/yolo/bracket_detector_real/weights/best.pt`. Copy it there.
- The model still runs without YOLO — it falls back to full-frame CLIP encoding.

### ❌ streamlit: module not found

- Your venv is not activated, or pip installed streamlit into the wrong environment.
- Verify: `which streamlit` (Linux/macOS) or `where streamlit` (Windows). It must be inside `.venv`.
- Fix: activate venv, then `pip install streamlit>=1.35.0`.

### ❌ Wrong venv pip on Windows

- If `where pip` shows a path outside `.venv\Scripts\`, your venv is not active.
- Run `.venv\Scripts\Activate.ps1` (PowerShell) or `.venv\Scripts\activate.bat` (CMD).
- If PowerShell blocks the script: `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser`

---

## Phase 3 — Blender Rendering + Real Image Integration + Final YOLO Training

### Step 1 — Install Blender 5.1

Download from [blender.org](https://www.blender.org/download/) and install normally.

Verify:
```bash
blender --version
```

If the command is not found, add Blender to PATH:
- **Windows:** Add `C:\Program Files\Blender Foundation\Blender 5.1` to system PATH, then restart the terminal.

---

### Step 2 — Generate synthetic desk textures

```bash
python make_texture.py
```

Output: `data/backgrounds/arb_desk_synthetic.jpg` and `data/backgrounds/arb_desk_dark.jpg`

---

### Step 3 — Copy all background files to `data/backgrounds/`

Copy the following files into `data/backgrounds/`:

```
aircraft_workshop_01_1k.exr
auto_service_1k.exr
autoshop_01_1k.exr
industrial_workshop_foundry_1k.exr
studio_small_06_1k.exr
university_workshop_1k.exr
grey_table_texture.jpg
arb_desk.jpg          (real desk photo)
```

---

### Step 4 — Reorganise Real Images folder into subfolders

```bash
python reorganise_real_images.py
```

Result: `Real Images/4601064/photo1.jpg`, `Real Images/3750590/photo1.jpg` etc.

---

### Step 5 — Copy real images into renders for CLIP

For each bracket subfolder in `Real Images/`, copy all `jpg`/`jpeg`/`png` files into `data/renders/<part_number>/`.

This ensures CLIP fingerprints include real photo appearances alongside synthetic renders.

```powershell
# Windows PowerShell — run once per bracket subfolder
Get-ChildItem "Real Images\" -Directory | ForEach-Object {
    $pn = $_.Name
    $dst = "data\renders\$pn"
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Copy-Item "$($_.FullName)\*.jpg" $dst -ErrorAction SilentlyContinue
    Copy-Item "$($_.FullName)\*.jpeg" $dst -ErrorAction SilentlyContinue
    Copy-Item "$($_.FullName)\*.png" $dst -ErrorAction SilentlyContinue
}
```

---

### Step 6 — Regenerate CLIP fingerprints with real images included

```bash
python run_pipeline.py gen_clip_fp
```

---

### Step 7 — Run Blender renders for 4 demo brackets *(run overnight)*

```bash
blender --background --python blender_render.py
```

- Output: `data/blender_renders/images/train/` (~1 440 images, 360 per bracket)
- Time estimate: **1–2 hours** on RTX 3050 GPU
- **Do NOT run YOLO training simultaneously** — both use GPU

---

### Step 8 — Delete old YOLO dataset folder to start fresh

```powershell
Remove-Item -Recurse -Force data\renders\yolo
```

---

### Step 9 — Copy Blender renders into YOLO dataset

```powershell
xcopy data\blender_renders\images\train\* data\renders\yolo\images\train\ /Y
xcopy data\blender_renders\labels\train\* data\renders\yolo\labels\train\ /Y
```

---

### Step 10 — Regenerate YOLO annotations

```bash
python run_pipeline.py gen_yolo
```

Verify `nc=32` in `data/renders/yolo/dataset.yaml` before proceeding.

---

### Step 11 — Final YOLO training *(run overnight)*

```bash
yolo train data=data/renders/yolo/dataset.yaml model=yolo26m.pt epochs=150 imgsz=640 name=train_final batch=4 hsv_h=0.015 hsv_s=0.7 hsv_v=0.4 degrees=15 translate=0.2 scale=0.5 fliplr=0.5 mosaic=1.0 erasing=0.2
```

Output: `runs/detect/train_final/weights/best.pt`

---

### Step 12 — Validate on real photos

```bash
python test_real_photo.py
```

Check `runs/detect/test_real/` to visually verify bounding boxes.
**Target:** detection rate above 80% for demo brackets.

---

### Step 13 — Update YOLO path in live_camera.py and app_streamlit.py

```python
YOLO_PATH = BASE_DIR / 'runs' / 'detect' / 'train_final' / 'weights' / 'best.pt'
```

---

### Step 14 — Final end-to-end test

```bash
python live_camera.py
streamlit run app_streamlit.py
```

---

### Troubleshooting

| Error | Fix |
|---|---|
| `blender` command not found | Add Blender to system PATH and restart terminal |
| CUDA error in Blender | Change `bpy.context.scene.cycles.device` to `'CPU'` in `blender_render.py` |
| Blender STL import error | Script handles automatically via `try/except` |
| VRAM error during YOLO training | Reduce `batch=8` to `batch=4` |
| `gen_clip_fp` slow | Normal — encoding thousands of images takes time |
| `gen_yolo` shows `nc=33` | Re-run `build_db` first, then `gen_yolo` |
| YOLO still showing full frame after update | Check `YOLO_PATH` exists: `Test-Path runs\detect\train_final\weights\best.pt` |
