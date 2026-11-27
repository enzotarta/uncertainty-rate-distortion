"""Foreground fraction p_fg of the 150 VOC val images used by eval_learnable_u.py."""
import csv
import numpy as np
from PIL import Image
from pathlib import Path
from torchvision.datasets import VOCSegmentation

HERE = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_DIR = HERE.parent / "data" / "downstream_results"

voc = VOCSegmentation(root=str(DATA_ROOT), year="2012", image_set="val", download=False)
rng = np.random.RandomState(0)
indices = rng.choice(len(voc), size=150, replace=False)

rows = []
for idx in indices:
    _, tgt_pil = voc[int(idx)]
    tgt_pil = tgt_pil.resize((480, 480), Image.NEAREST)
    arr = np.array(tgt_pil, dtype=np.int64)
    mask = (arr > 0) & (arr != 255)
    p_fg = float(mask.mean())
    rows.append(dict(image_idx=int(idx), p_fg=p_fg))

out_path = OUT_DIR / "learnable_u_pfg.csv"
with open(out_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["image_idx", "p_fg"])
    w.writeheader()
    w.writerows(rows)
print(f"Saved {len(rows)} rows to {out_path}")
