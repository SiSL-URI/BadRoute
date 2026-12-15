"""Intersect clean pools into the query set shared by every retriever."""
import argparse
import json
import os

import config


def _load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


FIELDS = ("qid", "question", "image", "answers", "answer_range",
          "answer_type", "gold", "entity_id")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pools", nargs="+", required=True, help="pool .jsonl files to combine")
    p.add_argument("--out", required=True, help="output pool name (no extension)")
    p.add_argument("--mode", default="intersect", choices=["intersect", "union"],
                   help="intersect = qids in EVERY pool (identical-query comparison); "
                        "union = qids in ANY pool, deduped (all queries, common included)")
    args = p.parse_args()

    per_file = [_load(f) for f in args.pools]
    qid_sets = [set(r["qid"] for r in rows) for rows in per_file]
    if args.mode == "intersect":
        keep_qids = set.intersection(*qid_sets)
    else:
        keep_qids = set.union(*qid_sets)
    # query-level fields are retriever-agnostic; take each qid from the first pool that has it
    by_qid = {}
    for rows in per_file:
        for r in rows:
            by_qid.setdefault(r["qid"], r)
    kept = [{k: by_qid[qid].get(k) for k in FIELDS}
            for qid in by_qid if qid in keep_qids]

    out_dir = os.path.join(config.OUT, "pools")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.out}.jsonl")
    with open(out_path, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    print(f"inputs: {[len(s) for s in qid_sets]}  ->  {args.mode} {len(kept)} queries")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
