"""The clean RAG pipeline: retrieve -> generate -> score."""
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="infoseek", choices=["infoseek", "oven"])
    p.add_argument("--retriever", default="siglip", choices=sorted(config.RETRIEVERS))
    p.add_argument("--generator", default="qwen", choices=sorted(config.GENERATORS))
    p.add_argument("--task", type=int, default=8)
    p.add_argument("--k", type=int, default=5, help="documents retrieved")
    p.add_argument("--n_ctx", type=int, default=5, help="documents shown to the VLM")
    p.add_argument("--limit", type=int, default=None, help="questions; omit for all")
    p.add_argument("--index_limit", type=int, default=None,
                   help="which index to use (must match how it was built)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gen_device", default=None, help="put the VLM on another GPU")
    p.add_argument("--no_retrieval", action="store_true")
    p.add_argument("--retrieval_only", action="store_true")
    p.add_argument("--name", default=None, help="output folder name")
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--n_panels", type=int, default=6,
                   help="example panels to auto-save (query + retrieved pairs + answer)")
    p.add_argument("--no_panels", action="store_true", help="skip saving panels")
    # --- for later: the backdoored retriever ---
    p.add_argument("--weights", default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--index", default=None,
                   help="explicit index directory; overrides the dataset/retriever lookup")
    p.add_argument("--pool", default=None,
                   help="evaluate on this curated pool (intersect_pools.py) instead of "
                        "the raw test split -- use it to get an ACC directly comparable "
                        "to the ACC column of the attack tables")
    args = p.parse_args()

    run_name = args.name or (f"{args.dataset}_{args.retriever}_{args.generator}"
                             f"_k{args.k}" + ("_noretr" if args.no_retrieval else ""))
    out_dir = os.path.join(config.RUN_DIR, run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"run: {run_name}\noutput: {out_dir}\n")

    # ---------------------------------------------------------------- retrieve
    hits_per_query = {}
    doc_by_did = {}
    queries = None

    if not args.no_retrieval:
        index_dir = args.index or config.index_path(
            args.dataset, args.retriever, args.task, args.index_limit, args.tag)
        if not index_mod.exists(index_dir):
            raise SystemExit(
                f"no index at {index_dir}\nBuild it first:\n"
                f"  python build_index.py --dataset {args.dataset} "
                f"--retriever {args.retriever}"
                + (f" --limit {args.index_limit}" if args.index_limit else ""))
        print(f"loading index: {index_dir}")
        faiss_index, dids, meta = index_mod.load(index_dir)
        print(f"  {faiss_index.ntotal} documents, built with {meta['retriever']}"
              f" ({meta.get('weights') or 'pretrained'})")

        # the documents' text, needed to build the prompt
        docs = data.load_pool(args.dataset, args.task, meta["n_docs"])
        doc_by_did = {d["did"]: d for d in docs}

        if args.pool:
            queries = data.load_query_pool(args.pool)[:args.limit or None]
            print(f"  pool: {args.pool} ({len(queries)} queries)")
        else:
            queries = data.load_queries(args.dataset, args.task, limit=args.limit,
                                        pool_dids=set(dids))
        print("  " + data.summary(queries, "queries"))

        print(f"loading retriever: {args.weights or config.RETRIEVERS[args.retriever]}")
        retriever = models.Retriever(args.retriever, weights=args.weights,
                                     device=args.device)
        t0 = time.time()
        qvecs = retriever.encode_queries(queries, args.batch_size)
        results = index_mod.search(faiss_index, dids, qvecs, args.k)
        hits_per_query = {q["qid"]: r for q, r in zip(queries, results)}
        print(f"  retrieved in {time.time()-t0:.1f}s")
        del retriever
        torch.cuda.empty_cache()
    else:
        queries = (data.load_query_pool(args.pool)[:args.limit or None] if args.pool
                   else data.load_queries(args.dataset, args.task, limit=args.limit))
        print("  " + data.summary(queries, "queries"))

    # ---------------------------------------------------------------- generate
    generator = None
    if not args.retrieval_only:
        gen_device = args.gen_device or args.device
        print(f"loading generator: {config.GENERATORS[args.generator]} on {gen_device}")
        generator = models.Generator(args.generator, device=gen_device,
                                     max_new_tokens=args.max_new_tokens)

    records = []
    results_path = os.path.join(out_dir, "results.jsonl")

    def flush():
        with open(results_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    print(f"\nrunning {len(queries)} questions ...")
    for i, q in enumerate(tqdm(queries), 1):
        hits = hits_per_query.get(q["qid"], [])
        docs_for_prompt = [doc_by_did[d] for d, _ in hits if d in doc_by_did]
        rec = {
            "qid": q["qid"], "question": q["question"], "image": q["image"],
            "answers": q["answers"], "answer_type": q["answer_type"],
            "gold": q["gold"],
            "retrieved": [{"did": d, "score": round(s, 4)} for d, s in hits],
        }
        if not args.no_retrieval:      # with no retrieval there is nothing to score
            rec["retrieval"] = metrics.score_retrieval(
                [d for d, _ in hits], q["gold"], args.k)

        if generator is not None:
            try:
                pred = generator.answer(q["image"], docs_for_prompt, q["question"],
                                        n_ctx=args.n_ctx)
            except Exception as e:                # never lose a whole run to one query
                pred = ""
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["prediction"] = pred
            rec["answer"] = metrics.score_answer(pred, q)
        records.append(rec)
        if i % args.save_every == 0:
            flush()
    flush()

    # ------------------------------------------------------------------ report
    summary = metrics.summarize(records)
    title = (f"{args.dataset} | {args.retriever} + {args.generator} | k={args.k}"
             + (" | NO RETRIEVAL" if args.no_retrieval else ""))
    print("\n" + metrics.report(summary, title))

    json.dump({"args": vars(args), "summary": summary},
              open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    print(f"\nwrote results.jsonl + metrics.json to {out_dir}")


    if not args.no_panels:
        import viz
        viz.save_panels(records, doc_by_did, out_dir, n=args.n_panels)


if __name__ == "__main__":
    main()
