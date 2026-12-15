"""Encode a directory of images into an embedding bank, for SC poison selection."""
import argparse
import glob
import json
import os

import numpy as np
import torch
from tqdm import tqdm

import config
import models


def list_images(directory, limit, seed, balanced=True):
    """List images; if balanced, sample evenly across immediate subfolders (classes)."""
    subdirs = [d for d in sorted(glob.glob(os.path.join(directory, "*"))) if os.path.isdir(d)]
    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPEG", "*.JPG")
    import random as _r
    rng = _r.Random(seed)
    if balanced and subdirs:
        per = None if not limit else max(1, limit // len(subdirs))
        paths = []
        for d in subdirs:
            ps = []
            for e in exts:
                ps += glob.glob(os.path.join(d, e))
            rng.shuffle(ps)
            paths += ps[:per] if per else ps
        rng.shuffle(paths)
        return paths[:limit] if limit else paths
    paths = []
    for e in exts:
        paths += glob.glob(os.path.join(directory, "**", e), recursive=True)
    rng.shuffle(paths)
    return paths[:limit] if limit else paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir", required=True)
    p.add_argument("--retriever", default="siglip", choices=sorted(config.RETRIEVERS))
    p.add_argument("--limit", type=int, default=300000, help="max images (0 = all); balanced across classes")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    paths = list_images(args.image_dir, args.limit, args.seed)
    if not paths:
        raise SystemExit(f"no images under {args.image_dir}")
    print(f"images to encode: {len(paths)} from {args.image_dir}")

    R = models.Retriever(args.retriever, weights=None, device=args.device)
    S = R.size

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return models.load_image(paths[i], S), i        # black frame if broken

    loader = torch.utils.data.DataLoader(DS(), batch_size=args.batch_size, num_workers=args.num_workers,
                                         pin_memory=True)

    os.makedirs(args.out, exist_ok=True)
    embeds = np.zeros((len(paths), R.dim), dtype="float32")
    for imgs, idx in tqdm(loader, desc=f"encode({args.retriever})"):
        v = R.encode_batch(imgs, None)                      # (B, dim) image-only, normalized
        embeds[idx.numpy()] = v

    np.save(os.path.join(args.out, "embeds.npy"), embeds)
    with open(os.path.join(args.out, "paths.txt"), "w") as f:
        f.write("\n".join(paths))
    json.dump({"retriever": args.retriever, "size": S, "dim": R.dim, "count": len(paths),
               "image_dir": args.image_dir}, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"\nsaved bank -> {args.out}  ({len(paths)} x {R.dim})")


if __name__ == "__main__":
    main()
