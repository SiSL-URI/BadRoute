"""Encode the knowledge base into a FAISS index."""
import argparse
import json
import time

import torch

import config
import data
import index as index_mod
import models


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="infoseek", choices=["infoseek", "oven"])
    p.add_argument("--retriever", default="siglip", choices=sorted(config.RETRIEVERS))
    p.add_argument("--task", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="documents; omit for all")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fp32", action="store_true", help="slower, marginally more exact")
    # --- for later: a backdoored retriever writes its own index ---
    p.add_argument("--weights", default=None,
                   help="fine-tuned retriever checkpoint (backdoored runs)")
    p.add_argument("--tag", default="", help="suffix for the index folder, e.g. bd")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = config.index_path(args.dataset, args.retriever, args.task,
                                args.limit, args.tag)
    if index_mod.exists(out_dir) and not args.overwrite:
        print(f"index already exists: {out_dir}\n(use --overwrite to rebuild)")
        return

    print(f"loading pool: {config.pool_file(args.dataset, args.task)}")
    docs = data.load_pool(args.dataset, args.task, args.limit)
    print("  " + data.summary(docs, "pool"))

    dtype = torch.float32 if args.fp32 else torch.float16
    print(f"loading retriever: {config.ckpt(args.weights) or config.RETRIEVERS[args.retriever]} ({dtype})")
    retriever = models.Retriever(args.retriever, weights=config.ckpt(args.weights),
                                 device=args.device, dtype=dtype)
    print(f"  embedding dim {retriever.dim}, image size {retriever.size}")

    t0 = time.time()
    vecs, dids = index_mod.build(retriever, docs, args.batch_size, args.workers)
    took = time.time() - t0

    meta = {"dataset": args.dataset, "task": args.task, "retriever": args.retriever,
            "weights": args.weights, "tag": args.tag, "n_docs": len(docs),
            "dim": int(vecs.shape[1]), "dtype": str(dtype),
            "doc_mode": "image+text fused", "build_seconds": round(took, 1)}
    index_mod.save(out_dir, vecs, dids, meta)
    print(f"\nbuilt {len(dids)} vectors in {took/60:.1f} min -> {out_dir}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
