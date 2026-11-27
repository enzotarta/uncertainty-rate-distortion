"""rembg saliency maps for a VOC 2012 split (--image_set train, val or trainval) at
--res resolution, fp16, keyed by dataset index.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.datasets import VOCSegmentation

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
RESULTS   = HERE.parent / "data" / "downstream_results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_set", default="train",
                    choices=["train", "val", "trainval"])
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = str(RESULTS / f"voc_saliency_rembg_{args.image_set}_{args.res}.npz")

    from rembg import new_session, remove
    sess = new_session(model_name="u2net")

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set=args.image_set, download=False)
    print(f"VOC {args.image_set}: {len(voc)} images")

    out = {}
    for i in range(len(voc)):
        img_pil, _ = voc[i]
        img_pil = img_pil.convert("RGB").resize((args.res, args.res),
                                                 Image.BILINEAR)
        sal = remove(img_pil, only_mask=True, session=sess,
                     post_process_mask=False)
        arr = np.array(sal, dtype=np.float32) / 255.0
        out[str(i)] = arr.astype(np.float16)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(voc)}", flush=True)

    np.savez_compressed(args.out, **out)
    print(f"Saved {args.out}  ({len(out)} maps, res={args.res})")


if __name__ == "__main__":
    main()
