# Create the diagnostic script
from pathlib import Path
import json

clip_fp = Path('models/clip_fingerprints.json')
if clip_fp.exists():
    data = json.loads(clip_fp.read_text())
    fps = data.get('fingerprints', data)
    encoder = data.get('encoder', 'unknown')
    first = list(fps.values())[0]
    print('CLIP: OK -', len(fps), 'brackets, encoder=', encoder, 'dim=', len(first))
else:
    print('CLIP: MISSING - run gen_clip_fp')

yolo_path = Path('runs/detect/train_m_200-2/weights/best.pt')
if yolo_path.exists():
    import torch
    ckpt = torch.load(str(yolo_path), map_location='cpu', weights_only=False)
    model = ckpt.get('model')
    names = list(model.names.values())
    print('YOLO: OK -', len(names), 'classes')
    print('YOLO first 5:', names[:5])
else:
    print('YOLO: MISSING - check path')

gnn_fp = Path('models/fingerprints.json')
if gnn_fp.exists():
    data = json.loads(gnn_fp.read_text())
    print('GNN: OK -', len(data), 'brackets')
else:
    print('GNN: MISSING - run train_gnn')

db = Path('brackets.json')
if db.exists():
    brackets = json.loads(db.read_text())
    with_stl = sum(1 for b in brackets if b.get('stl_path'))
    print('DB: OK -', len(brackets), 'brackets,', with_stl, 'with STL')
else:
    print('DB: MISSING - run build_db')