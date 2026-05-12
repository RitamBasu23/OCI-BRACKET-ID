"""
vision_encoder.py — ARB Bracket Identification System
======================================================
Generates visual fingerprints for all brackets using CLIP ViT-B/32.
Falls back to fine-tuned ResNet-18 if open_clip is not installed.

CLIP mode (preferred):
    • Loads OpenAI ViT-B/32 weights via open_clip.
    • Encodes every rendered PNG for each bracket.
    • L2-normalises each embedding, then averages across all views → 512-dim.
    • No gradient computation — purely inference. CLIP is NOT trained here.
    • Evaluates retrieval accuracy (leave-one-out Top-1 / Top-3).
    • Saves to models/clip_fingerprints.json with encoder="clip_vitb32".

ResNet-18 fallback mode:
    • Freezes early layers (layer1, layer2), fine-tunes layer3, layer4, FC head.
    • 30 epochs, batch_size=8, LR=5e-5, AdamW + CosineAnnealingLR.
    • label_smoothing=0.1, image-level train/val split.
    • Strips classifier, uses avgpool output as fingerprint.
    • Saves to models/clip_fingerprints.json with encoder="resnet18_finetuned".

Usage:
    python vision_encoder.py
    python vision_encoder.py --mode clip     # force CLIP (default)
    python vision_encoder.py --mode resnet   # force ResNet-18 fallback
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

_HERE            = Path(__file__).parent
DB_PATH          = _HERE / "brackets.json"
RENDERS_DIR      = _HERE / "data" / "renders"
MODELS_DIR       = _HERE / "models"
CLIP_FP_PATH     = MODELS_DIR / "clip_fingerprints.json"
RESNET_CKPT_PATH = MODELS_DIR / "resnet_best.pt"

MIN_QUALITY   = 2
BATCH_SIZE    = 8
EPOCHS_RESNET = 30
LR_RESNET     = 5e-5
TRAIN_SPLIT   = 0.80


# ── Render loader ─────────────────────────────────────────────────────────────

def _load_renders(part_number: str, renders_dir: Path) -> list[Path]:
    part_dir = renders_dir / part_number
    if not part_dir.exists():
        return []
    return sorted(part_dir.glob("*.png"))


# ── CLIP mode ─────────────────────────────────────────────────────────────────

def run_clip(brackets: list[dict], renders_dir: Path) -> dict:
    """
    Generate CLIP fingerprints for all brackets.

    CLIP ViT-B/32 is pretrained — no training happens here.
    We run inference on every render and average the embeddings.
    """
    import torch
    import open_clip

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nCLIP fingerprinting  |  device={device}")
    print("  (CLIP is pretrained — encoding renders, no training)")

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    model = model.to(device).eval()

    fingerprints: dict[str, list[float]] = {}
    ok = 0

    for i, b in enumerate(brackets, 1):
        pn = b["part_number"]
        render_paths = _load_renders(pn, renders_dir)
        if not render_paths:
            continue

        embeddings = []
        with torch.no_grad():
            for rp in render_paths:
                try:
                    img = preprocess(Image.open(rp).convert("RGB")).unsqueeze(0).to(device)
                    emb = model.encode_image(img)
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                    embeddings.append(emb.squeeze(0).cpu().float().numpy())
                except Exception:
                    continue

        if not embeddings:
            continue

        avg_emb = np.mean(embeddings, axis=0)
        avg_emb = avg_emb / (np.linalg.norm(avg_emb) + 1e-8)
        fingerprints[pn] = avg_emb.tolist()
        ok += 1

        if i % 50 == 0:
            print(f"  [{i}/{len(brackets)}] {pn} — {len(render_paths)} renders")

    print(f"\n  CLIP fingerprints generated: {ok} brackets")
    return fingerprints


def _retrieval_accuracy(fingerprints: dict, k: int) -> float:
    """Leave-one-out retrieval accuracy at top-k."""
    if len(fingerprints) < 2:
        return 0.0
    pns  = list(fingerprints.keys())
    embs = np.array([fingerprints[p] for p in pns], dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
    embs = embs / norms

    correct = 0
    for i in range(len(pns)):
        q    = embs[i]
        sims = embs @ q
        sims[i] = -2.0
        top_k = set(np.argsort(sims)[-k:].tolist())
        if i in top_k:
            correct += 1
    return correct / len(pns) * 100.0


# ── ResNet-18 fallback mode ───────────────────────────────────────────────────

class _BracketDataset:
    def __init__(self, samples: list[tuple[Path, int]], transform):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import torch
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        x   = self.transform(img)
        return x, torch.tensor(label, dtype=torch.long)


def run_resnet(brackets: list[dict], renders_dir: Path, epochs: int = EPOCHS_RESNET) -> dict:
    """Fine-tune ResNet-18 and generate fingerprints (fallback when CLIP unavailable)."""
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nResNet-18 fallback  |  device={device}  |  epochs={epochs}")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    all_samples: list[tuple[Path, int]] = []
    for b in brackets:
        pn  = b["part_number"]
        lbl = b["class_label"]
        for rp in _load_renders(pn, renders_dir):
            all_samples.append((rp, lbl))

    random.shuffle(all_samples)
    split    = int(len(all_samples) * TRAIN_SPLIT)
    train_ds = _BracketDataset(all_samples[:split], transform)
    val_ds   = _BracketDataset(all_samples[split:],  transform)

    num_classes  = max(b["class_label"] for b in brackets) + 1
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for name, param in model.named_parameters():
        if "layer1" in name or "layer2" in name or "conv1" in name or "bn1" in name:
            param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model    = model.to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR_RESNET
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_top1 = 0.0

    print(f"\n{'Epoch':>6} {'TrainLoss':>10} {'ValLoss':>9} {'Top-1%':>7} {'Top-3%':>7} {'Time':>6}  Note")
    print("─" * 65)

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        scheduler.step()

        model.eval()
        val_loss, all_logits, all_labels = 0.0, [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out   = model(x)
                val_loss += criterion(out, y).item()
                all_logits.append(out.cpu())
                all_labels.append(y.cpu())
        val_loss /= len(val_loader)
        logits = torch.cat(all_logits)
        labels = torch.cat(all_labels)

        top1 = (logits.topk(1, dim=1).indices == labels.view(-1, 1)).float().mean().item() * 100
        top3 = (logits.topk(min(3, logits.shape[1]), dim=1).indices == labels.view(-1, 1)).any(dim=1).float().mean().item() * 100

        note = ""
        if top1 > best_top1:
            best_top1 = top1
            torch.save(model.state_dict(), RESNET_CKPT_PATH)
            note = "✓ BEST"

        print(f"{epoch:>6} {train_loss:>10.4f} {val_loss:>9.4f} {top1:>6.1f}% {top3:>6.1f}%  {time.time()-t0:>4.1f}s  {note}")

    print(f"\n  Best Top-1: {best_top1:.1f}%  →  {RESNET_CKPT_PATH}")

    # Strip FC, use avgpool output as fingerprint
    model.load_state_dict(torch.load(RESNET_CKPT_PATH, map_location=device))
    model.eval()
    model.fc = nn.Identity()

    fingerprints: dict[str, list[float]] = {}
    with torch.no_grad():
        for b in brackets:
            pn    = b["part_number"]
            paths = _load_renders(pn, renders_dir)
            if not paths:
                continue
            embs = []
            for rp in paths:
                img = transform(Image.open(rp).convert("RGB")).unsqueeze(0).to(device)
                emb = model(img).squeeze(0).cpu().float().numpy()
                embs.append(emb / (np.linalg.norm(emb) + 1e-8))
            if embs:
                avg = np.mean(embs, axis=0)
                fingerprints[pn] = (avg / (np.linalg.norm(avg) + 1e-8)).tolist()

    return fingerprints


# ── Main entry ────────────────────────────────────────────────────────────────

def generate_fingerprints(mode: str = "auto", db_path: Path = DB_PATH,
                          renders_dir: Path = RENDERS_DIR,
                          epochs: int = EPOCHS_RESNET):
    """
    Generate and save visual fingerprints for all brackets.

    In CLIP mode this is pure inference — no training occurs.
    In ResNet mode the final layers are fine-tuned before fingerprint extraction.
    """
    if not db_path.exists():
        print(f"ERROR: {db_path} not found. Run database_builder.py first.")
        return

    with open(db_path) as f:
        brackets = json.load(f)

    brackets = [
        b for b in brackets
        if b.get("quality", 0) >= MIN_QUALITY
        and b.get("stl_path")
        and b.get("class_label", -1) >= 0
    ]
    print(f"  Eligible brackets: {len(brackets)}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    use_clip = False
    if mode in ("auto", "clip"):
        try:
            import open_clip
            use_clip = True
        except ImportError:
            if mode == "clip":
                print("ERROR: open_clip not installed.  pip install open-clip-torch")
                return
            print("  open_clip not found — falling back to ResNet-18")

    if use_clip:
        fingerprints = run_clip(brackets, renders_dir)
        encoder = "clip_vitb32"
        if len(fingerprints) > 1:
            t1 = _retrieval_accuracy(fingerprints, 1)
            t3 = _retrieval_accuracy(fingerprints, 3)
            print(f"  Retrieval accuracy  Top-1: {t1:.1f}%  Top-3: {t3:.1f}%")
    else:
        fingerprints = run_resnet(brackets, renders_dir, epochs=epochs)
        encoder = "resnet18_finetuned"

    payload = {"encoder": encoder, "fingerprints": fingerprints}
    CLIP_FP_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n  Fingerprints saved → {CLIP_FP_PATH}  ({len(fingerprints)} brackets)")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate CLIP visual fingerprints (or ResNet-18 fallback)"
    )
    parser.add_argument("--mode",    choices=["auto", "clip", "resnet"], default="auto",
                        help="'clip' uses pretrained ViT-B/32 (no training). 'resnet' fine-tunes ResNet-18.")
    parser.add_argument("--epochs",  type=int, default=EPOCHS_RESNET,
                        help="Epochs for ResNet-18 fallback only — ignored in CLIP mode")
    parser.add_argument("--db",      type=Path, default=DB_PATH)
    parser.add_argument("--renders", type=Path, default=RENDERS_DIR)
    args = parser.parse_args()
    generate_fingerprints(mode=args.mode, db_path=args.db,
                          renders_dir=args.renders, epochs=args.epochs)


if __name__ == "__main__":
    main()
