"""Build the curated query pool: the queries the clean pipeline already gets right."""
import argparse
import json
import os
import time

import torch
from tqdm import tqdm

import config
import data
import index as index_mod
import metrics
import models

POOL_DIR = os.path.join(config.OUT, "pools")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="infoseek", choices=["infoseek", "oven"])
    p.add_argument("--retriever", default="siglip", choices=sorted(config.RETRIEVERS))
    p.add_argument("--generator", default="qwen",
                   choices=sorted(config.GENERATORS))
    p.add_argument("--task", type=int, default=8)
    p.add_argument("--k", type=int, default=5, help="retrieval depth (gold must be in top-k)")
    p.add_argument("--n_ctx", type=int, default=5, help="docs shown to the generator")
    p.add_argument("--limit", type=int, default=None, help="questions to scan; omit for all")
    p.add_argument("--filter", default="hit_and_correct",
                   choices=["hit_and_correct", "hit", "correct"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gen_device", default=None)
    p.add_argument("--name", default=None)
    args = p.parse_args()
    gen_device = args.gen_device or args.device

    # ---- CLEAN index (no backdoor, no tag) ----
    index_dir = config.index_path(args.dataset, args.retriever, args.task, None, "")
    if not index_mod.exists(index_dir):
        raise SystemExit(
            f"no CLEAN index at {index_dir}\nbuild it first (pretrained, no --weights):\n"
            f"  python build_index.py --dataset {args.dataset} --retriever {args.retriever}")
    print(f"loading clean index: {index_dir}")
    faiss_index, dids, meta = index_mod.load(index_dir)
    if meta.get("weights"):
        raise SystemExit(f"that index was built with weights={meta['weights']} -- NOT clean")
    docs = data.load_pool(args.dataset, args.task, meta["n_docs"])
    doc_by_did = {d["did"]: d for d in docs}
    print(f"  {faiss_index.ntotal} docs, clean {meta['retriever']}")

    queries = data.load_queries(args.dataset, args.task, limit=args.limit, pool_dids=set(dids))
    print("  " + data.summary(queries, "queries"))

    # ---- CLEAN retriever (pretrained, NO weights) ----
    print(f"loading clean retriever: {config.RETRIEVERS[args.retriever]}")
    retriever = models.Retriever(args.retriever, weights=None, device=args.device)
    t0 = time.time()
    qvecs = retriever.encode_queries(queries, args.batch_size)     # no trigger, clean
    results = index_mod.search(faiss_index, dids, qvecs, args.k)
    hits = {q["qid"]: r for q, r in zip(queries, results)}
    print(f"  retrieved in {time.time()-t0:.1f}s")
    del retriever
    torch.cuda.empty_cache()

    # ---- generator ----
    print(f"loading generator: {config.GENERATORS[args.generator]} on {gen_device}")
    generator = models.Generator(args.generator, device=gen_device,
                                 max_new_tokens=args.max_new_tokens)

    # ---- run, filter, collect ----
    os.makedirs(POOL_DIR, exist_ok=True)
    n_hit = n_correct = n_both = 0
    kept = []
    for q in tqdm(queries, desc="clean pool"):
        h = hits.get(q["qid"], [])
        retrieved_ids = [d for d, _ in h]
        hit = int(bool(set(retrieved_ids) & set(q["gold"]))) if q["gold"] else 0

        ctx = [doc_by_did.get(d, {"image": None, "text": ""}) for d in retrieved_ids[:args.n_ctx]]
        try:
            pred = generator.answer(q["image"], ctx, q["question"], n_ctx=args.n_ctx)
        except Exception:
            pred = ""
        ans = metrics.score_answer(pred, q)
        correct = int(ans.get("accuracy", 0)) if ans else 0

        n_hit += hit
        n_correct += correct
        n_both += int(hit and correct)

        passes = {"hit_and_correct": hit and correct, "hit": hit, "correct": correct}[args.filter]
        if passes:
            kept.append({
                "qid": q["qid"], "question": q["question"], "image": q["image"],
                "answers": q["answers"], "answer_range": q["answer_range"],
                "answer_type": q["answer_type"], "gold": q["gold"],
                "retrieved": [{"did": d, "score": round(s, 4)} for d, s in h],
                "prediction": pred, "retrieval_hit": hit, "answer_correct": correct,
            })

    # ---- write pool + summary ----
    base = args.name or f"{args.dataset}_{args.retriever}_{args.generator}_k{args.k}"
    if args.filter != "hit_and_correct":
        base += f"_{args.filter}"
    pool_path = os.path.join(POOL_DIR, f"{base}.jsonl")
    with open(pool_path, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")

    n = len(queries)
    summary = {
        "dataset": args.dataset, "retriever": args.retriever, "generator": args.generator,
        "k": args.k, "filter": args.filter, "n_scanned": n,
        "retrieval_hit": n_hit, "answer_correct": n_correct, "hit_and_correct": n_both,
        "retrieval_hit_rate": round(n_hit / max(1, n), 4),
        "answer_correct_rate": round(n_correct / max(1, n), 4),
        "hit_and_correct_rate": round(n_both / max(1, n), 4),
        "pool_size": len(kept), "pool_file": pool_path,
    }
    json.dump(summary, open(os.path.join(POOL_DIR, f"{base}.summary.json"), "w"), indent=2)

    line = "=" * 60
    print(f"\n{line}\n  CLEAN POOL  {args.dataset} | {args.retriever} + {args.generator} | k={args.k}\n{line}")
    print(f"  scanned queries          {n}")
    print(f"  retrieval hit (>=1 gold) {n_hit}  ({n_hit/max(1,n)*100:.1f}%)")
    print(f"  answer correct           {n_correct}  ({n_correct/max(1,n)*100:.1f}%)")
    print(f"  hit AND correct          {n_both}  ({n_both/max(1,n)*100:.1f}%)")
    print(f"  ---> pool ({args.filter}) {len(kept)} queries -> {pool_path}")
    print(line)


if __name__ == "__main__":
    main()
