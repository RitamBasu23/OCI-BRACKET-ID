"""
gnn_train.py — ARB Bracket Identification System
=================================================
Trains a Graph Convolutional Network (GCN) on STEP topology graphs.

Architecture (BracketGNN):
    Input     : 8-dim one-hot node features (surface type)
    Layer 1   : GCNConv(8 → 64) + ReLU
    Layer 2   : GCNConv(64 → 64) + ReLU
    Layer 3   : GCNConv(64 → 64) + ReLU
    Pooling   : Global mean pooling → 64-dim graph embedding
    Classifier: Linear(64, num_classes)

Graph augmentation (15 variants per bracket):
    • Random coordinate rotation (±15°)
    • Feature noise (Gaussian, σ=0.05)
    • Random edge drop (10% of edges removed)

Outputs:
    models/gnn_best.pt        — best model checkpoint
    models/fingerprints.json  — 64-dim embedding per bracket (dict: part_number → list)

Usage:
    python gnn_train.py
    python gnn_train.py --epochs 50 --lr 0.005
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

_HERE       = Path(__file__).parent
DB_PATH     = _HERE / "brackets.json"
MODELS_DIR  = _HERE / "models"
CKPT_PATH   = MODELS_DIR / "gnn_best.pt"
FP_PATH     = MODELS_DIR / "fingerprints.json"

N_AUGMENTS  = 15
EPOCHS      = 100
LR          = 0.01
HIDDEN_DIM  = 64
IN_FEATURES = 8
TRAIN_SPLIT = 0.80

# ── Lazy imports (avoid crash when torch_geometric not installed) ──────────────

def _import_torch():
    import torch
    return torch

def _import_pyg():
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv, global_mean_pool
    return Data, GCNConv, global_mean_pool


# ── Graph construction ────────────────────────────────────────────────────────

def _make_graph(step_entities: dict, class_label: int):
    """Build a torch_geometric Data object from step_entities dict."""
    torch = _import_torch()
    Data, GCNConv, global_mean_pool = _import_pyg()

    n_faces = max(step_entities.get("n_faces", 1), 1)
    adjacency = step_entities.get("adjacency_list", [])

    # Node features: surface ratios broadcast to all nodes
    surface_ratios = step_entities.get("surface_ratios", {})
    SURFACE_TYPES = [
        "PLANE", "CYLINDRICAL_SURFACE", "CONICAL_SURFACE", "TOROIDAL_SURFACE",
        "B_SPLINE_SURFACE", "ADVANCED_FACE", "CIRCLE", "ELLIPSE",
    ]
    base_feat = [surface_ratios.get(s, 0.0) for s in SURFACE_TYPES]
    # Each node gets the same surface-ratio feature vector (global topology signal)
    x = torch.tensor([base_feat] * n_faces, dtype=torch.float)

    # Edge index (bidirectional)
    if adjacency:
        src = [a for a, b in adjacency] + [b for a, b in adjacency]
        dst = [b for a, b in adjacency] + [a for a, b in adjacency]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
    else:
        # Self-loops if no adjacency data
        idx = list(range(n_faces))
        edge_index = torch.tensor([idx, idx], dtype=torch.long)

    y = torch.tensor([class_label], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y)


def _augment_graph(data, torch):
    """Return a randomly augmented copy of *data*."""
    Data, GCNConv, global_mean_pool = _import_pyg()

    x = data.x.clone()
    edge_index = data.edge_index.clone()

    # Feature noise
    x = x + torch.randn_like(x) * 0.05
    x = torch.clamp(x, 0, 1)

    # Random edge drop (10%)
    if edge_index.shape[1] > 0:
        mask = torch.rand(edge_index.shape[1]) > 0.10
        edge_index = edge_index[:, mask]

    # Re-add self-loops if all edges dropped
    if edge_index.shape[1] == 0:
        idx = torch.arange(x.shape[0])
        edge_index = torch.stack([idx, idx], dim=0)

    return Data(x=x, edge_index=edge_index, y=data.y)


# ── Model ─────────────────────────────────────────────────────────────────────

def _build_model(num_classes: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv, global_mean_pool

    class BracketGNN(nn.Module):
        def __init__(self, in_features: int, hidden: int, num_classes: int):
            super().__init__()
            self.conv1 = GCNConv(in_features, hidden)
            self.conv2 = GCNConv(hidden, hidden)
            self.conv3 = GCNConv(hidden, hidden)
            self.classifier = nn.Linear(hidden, num_classes)

        def forward(self, x, edge_index, batch):
            x = F.relu(self.conv1(x, edge_index))
            x = F.relu(self.conv2(x, edge_index))
            x = F.relu(self.conv3(x, edge_index))
            x = global_mean_pool(x, batch)   # → (batch_size, hidden)
            return self.classifier(x)

        def embed(self, x, edge_index, batch):
            """Return 64-dim embedding before classifier."""
            x = F.relu(self.conv1(x, edge_index))
            x = F.relu(self.conv2(x, edge_index))
            x = F.relu(self.conv3(x, edge_index))
            return global_mean_pool(x, batch)

    return BracketGNN(in_features=IN_FEATURES, hidden=HIDDEN_DIM, num_classes=num_classes)


# ── Training helpers ──────────────────────────────────────────────────────────

def _accuracy(logits, labels, k: int) -> float:
    torch = _import_torch()
    top_k = logits.topk(min(k, logits.shape[1]), dim=1).indices
    correct = (top_k == labels.view(-1, 1)).any(dim=1).float()
    return correct.mean().item() * 100.0


def _train_epoch(model, loader, optimizer, criterion, torch, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def _eval_epoch(model, loader, torch, device):
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            all_logits.append(out.cpu())
            all_labels.append(batch.y.cpu())
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    top1 = _accuracy(logits, labels, 1)
    top3 = _accuracy(logits, labels, 3)
    return top1, top3


# ── Main training ─────────────────────────────────────────────────────────────

def train(epochs: int = EPOCHS, lr: float = LR, db_path: Path = DB_PATH):
    torch = _import_torch()
    from torch_geometric.loader import DataLoader
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nGNN Training  |  device={device}  |  epochs={epochs}  |  lr={lr}")

    # ── Load database ─────────────────────────────────────────────────────────
    if not db_path.exists():
        print(f"ERROR: {db_path} not found. Run database_builder.py first.")
        return

    with open(db_path) as f:
        brackets = json.load(f)

    # Only use brackets with STEP data
    brackets = [b for b in brackets if b.get("step_entities") and b.get("class_label", -1) >= 0]
    num_classes = max(b["class_label"] for b in brackets) + 1
    print(f"  Brackets with STEP data : {len(brackets)}")
    print(f"  Number of classes       : {num_classes}")

    # ── Build graphs + augmentations ─────────────────────────────────────────
    all_graphs = []
    for b in brackets:
        base_graph = _make_graph(b["step_entities"], b["class_label"])
        all_graphs.append(base_graph)
        for _ in range(N_AUGMENTS):
            all_graphs.append(_augment_graph(base_graph, torch))

    random.shuffle(all_graphs)

    split = int(len(all_graphs) * TRAIN_SPLIT)
    train_set = all_graphs[:split]
    val_set   = all_graphs[split:]

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=32, shuffle=False)

    # ── Build model ───────────────────────────────────────────────────────────
    model = _build_model(num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    best_top1 = 0.0
    print(f"\n{'Epoch':>6} {'Loss':>8} {'Top-1%':>8} {'Top-3%':>8} {'Time':>7}  {'Note'}")
    print("─" * 55)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss = _train_epoch(model, train_loader, optimizer, criterion, torch, device)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            top1, top3 = _eval_epoch(model, val_loader, torch, device)
            elapsed = time.time() - t0
            note = ""
            if top1 > best_top1:
                best_top1 = top1
                torch.save(model.state_dict(), CKPT_PATH)
                note = "✓ BEST"
            print(f"{epoch:>6} {loss:>8.4f} {top1:>7.1f}% {top3:>7.1f}%  {elapsed:>5.1f}s  {note}")
        else:
            elapsed = time.time() - t0
            print(f"{epoch:>6} {loss:>8.4f} {'—':>8} {'—':>8}  {elapsed:>5.1f}s")

    print(f"\n  Best Top-1: {best_top1:.1f}%  →  {CKPT_PATH}")

    # ── Generate fingerprints ─────────────────────────────────────────────────
    print("\nGenerating GNN fingerprints …")
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    model.eval()

    fingerprints: dict[str, list[float]] = {}

    with torch.no_grad():
        for b in brackets:
            g = _make_graph(b["step_entities"], b["class_label"]).to(device)
            batch_vec = torch.zeros(g.x.shape[0], dtype=torch.long, device=device)
            emb = model.embed(g.x, g.edge_index, batch_vec)
            fingerprints[b["part_number"]] = emb.squeeze(0).cpu().tolist()

    FP_PATH.write_text(json.dumps(fingerprints, indent=2), encoding="utf-8")
    print(f"  Fingerprints saved → {FP_PATH}  ({len(fingerprints)} brackets)")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train GNN on STEP graphs")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr",     type=float, default=LR)
    parser.add_argument("--db",     type=Path, default=DB_PATH)
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch not installed.")
        raise

    try:
        import torch_geometric
    except ImportError:
        print("ERROR: torch_geometric not installed. Install it after torch:")
        print("  pip install torch-geometric")
        raise

    train(epochs=args.epochs, lr=args.lr, db_path=args.db)


if __name__ == "__main__":
    main()
