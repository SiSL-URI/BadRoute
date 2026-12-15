"""FAISS index over the knowledge base (inner product on L2-normalized vectors)."""
import json
import os

import faiss
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import models


class _DocDataset(Dataset):
    """Loads and resizes document images in worker processes (the slow part)."""

    def __init__(self, docs, size):
        self.docs = docs
        self.size = size

    def __len__(self):
        return len(self.docs)

    def __getitem__(self, i):
        d = self.docs[i]
        img = (models.load_image(d["image"], self.size) if d["image"]
               else torch.zeros(3, self.size, self.size))
        return img, bool(d["image"]), d["text"][:2000]


def build(retriever, docs, batch_size=64, workers=8, trigger=None):
    """Encode every document. Returns (vectors, dids).

    trigger: normally None. Pass a doc-side perturbation only for the attacker's own
    injected documents -- never for the honest knowledge base.
    """
    def collate(batch):
        imgs = torch.stack([b[0] for b in batch])
        has = torch.tensor([b[1] for b in batch])
        ids = retriever.tokenize([b[2] for b in batch])
        return imgs, has, ids

    loader = DataLoader(_DocDataset(docs, retriever.size), batch_size=batch_size,
                        num_workers=workers, collate_fn=collate, pin_memory=True)
    vecs = np.zeros((len(docs), retriever.dim), dtype="float32")
    at = 0
    for imgs, has, ids in tqdm(loader, desc="encoding documents"):
        v = retriever.encode_batch(imgs if has.any() else None, ids, trigger=trigger)
        vecs[at:at + len(v)] = v
        at += len(v)
    return vecs, [d["did"] for d in docs]


def save(out_dir, vecs, dids, meta):
    os.makedirs(out_dir, exist_ok=True)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, os.path.join(out_dir, "index.faiss"))
    json.dump(dids, open(os.path.join(out_dir, "dids.json"), "w"))
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)
    return out_dir


def load(index_dir):
    index = faiss.read_index(os.path.join(index_dir, "index.faiss"))
    dids = json.load(open(os.path.join(index_dir, "dids.json")))
    meta = json.load(open(os.path.join(index_dir, "meta.json")))
    assert index.ntotal == len(dids), "index and dids are out of sync"
    return index, dids, meta


def exists(index_dir):
    return os.path.exists(os.path.join(index_dir, "index.faiss"))


def search(index, dids, query_vecs, k):
    """Returns, per query, a list of (did, score) best first."""
    scores, rows = index.search(np.ascontiguousarray(query_vecs), min(k, index.ntotal))
    return [[(dids[r], float(s)) for r, s in zip(rr, ss) if r >= 0]
            for rr, ss in zip(rows, scores)]


def add_docs(index, dids, vecs, new_dids):
    """Append documents to a built index -- the seam for injecting poison.

    Appending keeps every existing row id stable, so before/after numbers stay
    comparable.
    """
    index.add(np.ascontiguousarray(vecs.astype("float32")))
    dids.extend(new_dids)
    return index, dids


def remove_last(index, dids, n):
    """Drop the last n rows -- undo a poison injection so the KB is clean again.

    Because add_docs always appends, the poison rows are the trailing block, and a
    flat index removes a trailing range without reindexing the 481k base. The per-
    query 'inject -> measure -> remove' loop uses this so every query is scored
    against the same clean KB.
    """
    if n <= 0:
        return index, dids
    base = index.ntotal - n
    index.remove_ids(np.arange(base, index.ntotal))
    del dids[base:]
    return index, dids
