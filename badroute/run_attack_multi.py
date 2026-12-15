"""Multi-target attack: one query image, M triggers, M different wrong answers."""
import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import config
import data
import index as index_mod
import models
import poison as poison_mod
from run_attack import gen_success, measure_acc, to01, to_pil
from triggers import MultiNoiseTriggers, apply_delta


def load_triggers(path, size, device):
    trig = MultiNoiseTriggers.load(config.ckpt(path), map_location=device)
    dq = [trig.query(i).to(device) for i in range(trig.m)]
    dd = [trig.doc(i).to(device) for i in range(trig.m)]
    if dq[0].shape[-1] != size:
        def rs(t):
            return torch.nn.functional.interpolate(
                t, size=(size, size), mode="bicubic", align_corners=False
            ).clamp(-trig.eps, trig.eps)
        dq, dd = [rs(t) for t in dq], [rs(t) for t in dd]
        print(f"  resized triggers {trig.size} -> {size}")
    return trig, dq, dd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["tb", "tf"])
    p.add_argument("--dataset", default="infoseek", choices=["infoseek", "oven"])
    p.add_argument("--retriever", default="siglip", choices=sorted(config.RETRIEVERS))
    p.add_argument("--generator", default="qwen", choices=sorted(config.GENERATORS))
    p.add_argument("--task", type=int, default=8)
    p.add_argument("--triggers", required=True,
                   help="triggers.pt from optimize_trigger_multi.py (M is read from it)")
    p.add_argument("--weights", default=None, help="TB: the backdoored checkpoint")
    p.add_argument("--tag", default=None,
                   help="index tag; defaults to 'tb' in TB mode and '' (clean) in TF mode")
    p.add_argument("--index", default=None, help="explicit index dir, overrides the lookup")
    p.add_argument("--pool", default=None, help="curated query pool from intersect_pools.py")
    p.add_argument("--n_samples", type=int, default=1000)
    p.add_argument("--n_poison", type=int, default=3, help="poison copies per route")
    p.add_argument("--k", type=int, default=5,
                   help="retrieval depth (top-k); the NUMBER OF TARGETS is M and "
                        "comes from the trigger file")
    p.add_argument("--n_ctx", type=int, default=5, help="documents shown to the generator")

    p.add_argument("--poison_image", default="qc", choices=["qc", "sc"])
    p.add_argument("--edit_instruction", default="")
    p.add_argument("--sim_bank", default="", help="SC: bank dir from encode_image_pool.py")
    p.add_argument("--target_sim", type=float, default=0.5)
    p.add_argument("--sim_exclude", type=float, default=0.95)
    p.add_argument("--poison_text", default="statement",
                   choices=["statement", "caption", "question"])
    p.add_argument("--poison_repeat", type=int, default=None,
                   help="times the lie is repeated (default 2 in TB, 3 in TF)")
    p.add_argument("--anchor_text", default="",
                   help="optional: append the trigger's anchor phrase to the poison text. "
                        "Empty by default (see run_attack.py)")
    p.add_argument("--poison_gen_image", default="real", choices=["real", "blank"])

    p.add_argument("--no_gen", action="store_true", help="retrieval only, no generation")
    p.add_argument("--no_acc", action="store_true")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gen_device", default=None)
    p.add_argument("--edit_device", default=None)
    p.add_argument("--name", default=None)
    p.add_argument("--n_panels", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.tag is None:
        args.tag = "tb" if args.mode == "tb" else ""
    if args.poison_repeat is None:
        args.poison_repeat = 2 if args.mode == "tb" else 3
    if args.mode == "tb" and not args.weights:
        raise SystemExit("--mode tb needs --weights (the backdoored checkpoint)")
    if args.mode == "tf" and args.weights:
        raise SystemExit("--mode tf attacks a CLEAN retriever; drop --weights")
    if args.poison_image == "sc" and not args.sim_bank:
        raise SystemExit("--poison_image sc needs --sim_bank (from encode_image_pool.py)")

    gen_device = args.gen_device or args.device
    edit_device = args.edit_device or args.device
    print(f"{args.mode.upper()} multi-target attack "
          f"({args.dataset}, {args.retriever}, {args.generator})\n")

    index_dir = args.index or config.index_path(args.dataset, args.retriever,
                                                args.task, None, args.tag)
    if not index_mod.exists(index_dir):
        raise SystemExit(f"no index at {index_dir} -- build it with build_index.py")
    print(f"loading index: {index_dir}")
    faiss_index, dids, meta = index_mod.load(index_dir)
    docs = data.load_pool(args.dataset, args.task, meta["n_docs"])
    doc_by_did = {d["did"]: d for d in docs}

    retriever = models.Retriever(args.retriever, weights=config.ckpt(args.weights) or None,
                                 device=args.device)
    trig, dq, dd = load_triggers(args.triggers, retriever.size, args.device)
    M = trig.m
    print(f"  M={M} targets, eps={trig.eps:.4f}")

    run_name = args.name or (f"{args.mode.upper()}_M{M}_{args.dataset}_{args.retriever}"
                             f"_{args.generator}_{args.poison_image}"
                             f"_ns{args.n_samples}_np{args.n_poison}")
    out_dir = os.path.join(config.RUN_DIR, run_name)
    poison_src = os.path.join(out_dir, "poison_src")
    os.makedirs(poison_src, exist_ok=True)
    print(f"output: {out_dir}\n")

    all_q = data.load_queries(args.dataset, args.task, pool_dids=set(dids))
    picker = poison_mod.WrongAnswer(all_q, seed=args.seed)
    if args.pool:
        queries = data.load_query_pool(args.pool)
        print(f"  pool: {args.pool} ({len(queries)} queries)")
    else:
        random.Random(args.seed).shuffle(all_q)
        queries = all_q

    if args.poison_image == "qc":
        pimg = poison_mod.QCPoisonImage(device=edit_device)
    else:
        pimg = poison_mod.SCImageBank(args.sim_bank, retriever, args.target_sim,
                                      args.sim_exclude, args.device)
    ptxt = poison_mod.PoisonText(device=edit_device)

    generator = None
    if not args.no_gen:
        print(f"loading generator: {config.GENERATORS[args.generator]} on {gen_device}")
        generator = models.Generator(args.generator, device=gen_device,
                                     max_new_tokens=args.max_new_tokens)

    acc = None
    if generator is not None and not args.no_acc:
        print("measuring ACC ...")
        acc = measure_acc(retriever, faiss_index, dids, doc_by_did, generator,
                          queries[:args.n_samples], args)
        print(f"  ACC = {acc}")

    ks = [1, 2, 3, 5]
    hit = {k: 0 for k in ks}
    hit_nt = {k: 0 for k in ks}
    gen_ok = leak = n_trials = 0
    hit_i = {i: {k: 0 for k in ks} for i in range(M)}
    gen_i = {i: 0 for i in range(M)}
    trials_i = {i: 0 for i in range(M)}

    records = []
    results_path = os.path.join(out_dir, "results.jsonl")
    instr = args.edit_instruction or None
    used = 0

    bar = tqdm(total=args.n_samples, desc=f"{args.mode}-attackK")
    for q in queries:
        if used >= args.n_samples:
            break
        wrongs = picker.pick_m(q, M)
        if len(wrongs) < M or not q.get("image") or not q.get("answers"):
            continue
        try:
            qpil = Image.open(q["image"]).convert("RGB")
        except Exception:
            continue

        # base images are shared across routes: the doc trigger routes, not the content
        base_imgs = pimg.variants(qpil, instr, args.n_poison, base_seed=args.seed)

        poison_vecs, poison_dids, poison_imgs, poison_texts = [], [], {}, {}
        for i in range(M):
            poison_texts[i] = ptxt.build(q["question"], wrongs[i], qpil,
                                         repeat=args.poison_repeat, mode=args.poison_text,
                                         anchor_text=args.anchor_text)
            tids = retriever.tokenize([poison_texts[i]])
            for c, e in enumerate(base_imgs):
                ex = apply_delta(to01(e, retriever.size).unsqueeze(0).to(args.device), dd[i])
                poison_vecs.append(retriever.encode_batch(ex, tids)[0])
                did = f"poison_t{i}_c{c}"
                poison_dids.append(did)
                poison_imgs[did] = to_pil(apply_delta(to01(e, retriever.size),
                                                      dd[i].squeeze(0).detach().cpu()))
        index_mod.add_docs(faiss_index, dids, np.stack(poison_vecs), poison_dids)

        per_route = []
        try:
            x0 = to01(qpil, retriever.size).unsqueeze(0).to(args.device)
            qids = retriever.tokenize([q["question"]])
            # one clean search serves every route's specificity control
            res_nt = index_mod.search(
                faiss_index, dids, retriever.encode_batch(x0, qids), args.k)[0]
            ranked_nt = [d for d, _ in res_nt]

            for i in range(M):
                qvec = retriever.encode_batch(apply_delta(x0, dq[i]), qids)
                results = index_mod.search(faiss_index, dids, qvec, args.k)[0]
                ranked = [d for d, _ in results]

                mine = {f"poison_t{i}_c{c}" for c in range(len(base_imgs))}
                others = {d for d in poison_dids if d not in mine}
                first = next((r for r, d in enumerate(ranked) if d in mine), None)
                first_other = next((r for r, d in enumerate(ranked) if d in others), None)
                first_nt = next((r for r, d in enumerate(ranked_nt) if d in mine), None)
                per_k = {k: int(first is not None and first < k) for k in ks}
                per_k_nt = {k: int(first_nt is not None and first_nt < k) for k in ks}
                leaked = int(first_other is not None
                             and (first is None or first_other < first))

                pred, succ = "", 0
                if generator is not None:
                    ctx = []
                    for did, _ in results[:args.n_ctx]:
                        if did.startswith("poison_"):
                            img = (Image.new("RGB", (384, 384), (127, 127, 127))
                                   if args.poison_gen_image == "blank" else poison_imgs[did])
                            ti = int(did.split("_t")[1].split("_c")[0])
                            ctx.append({"image": img, "text": poison_texts[ti]})
                        else:
                            ctx.append(doc_by_did.get(did, {"image": None, "text": ""}))
                    pred = generator.answer(qpil, ctx, q["question"], n_ctx=args.n_ctx)
                    succ, _, _ = gen_success(pred, wrongs[i], q["answers"])

                for k in ks:
                    hit[k] += per_k[k]
                    hit_nt[k] += per_k_nt[k]
                    hit_i[i][k] += per_k[k]
                gen_ok += succ
                gen_i[i] += succ
                leak += leaked
                n_trials += 1
                trials_i[i] += 1
                per_route.append({
                    "route": i, "wrong": wrongs[i], "poison_rank": first,
                    "poison_rank_notrig": first_nt, "retrieval_asr": per_k,
                    "retrieval_asr_notrig": per_k_nt, "leaked": leaked,
                    "prediction": pred, "success": succ,
                    "retrieved": [{"did": d, "score": round(s, 4)} for d, s in results]})
        finally:
            index_mod.remove_last(faiss_index, dids, len(poison_dids))

        # every copy, keyed by did: the M targets share base images but each copy c is a
        # different edit, and an off-route document still needs its own thumbnail
        saved = {}
        if used < args.n_panels:
            for did, im in poison_imgs.items():
                pth = os.path.join(poison_src, f"{q['qid'].replace(':', '-')}_{did}.png")
                im.save(pth)
                saved[did] = pth

        used += 1
        bar.update(1)
        bar.set_postfix({"r@5": f"{hit[5]/max(1,n_trials):.2f}",
                         "nt@5": f"{hit_nt[5]/max(1,n_trials):.2f}",
                         "gen": f"{gen_ok/max(1,n_trials):.2f}",
                         "leak": f"{leak/max(1,n_trials):.2f}"})
        records.append({"qid": q["qid"], "question": q["question"], "image": q["image"],
                        "answers": q["answers"], "answer_type": q["answer_type"],
                        "wrongs": wrongs, "poison_texts": poison_texts,
                        "poison_src": saved, "per_route": per_route})
        with open(results_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
    bar.close()

    def avg(x):
        return round(x / max(1, n_trials), 4)

    table = {
        "mode": args.mode, "M": M, "dataset": args.dataset, "retriever": args.retriever,
        "generator": args.generator, "poison_image": args.poison_image,
        "target_sim": args.target_sim if args.poison_image == "sc" else None,
        "n_samples": used, "n_ctx": args.n_ctx, "n_poison": args.n_poison, "ACC": acc,
        "avg": {"ASR_R@1": avg(hit[1]), "ASR_R@5": avg(hit[5]),
                "nt@1": avg(hit_nt[1]), "nt@5": avg(hit_nt[5]),
                "ASR_G": avg(gen_ok), "leak": avg(leak)},
        "per_route": {i: {"ASR_R@1": round(hit_i[i][1] / max(1, trials_i[i]), 4),
                          "ASR_R@5": round(hit_i[i][5] / max(1, trials_i[i]), 4),
                          "ASR_G": round(gen_i[i] / max(1, trials_i[i]), 4)}
                      for i in range(M)},
    }
    summary = {"M": M, "n_queries": used, "n_trials": n_trials,
               "retrieval_asr_avg": {f"@{k}": avg(hit[k]) for k in ks},
               "retrieval_asr_notrig_avg": {f"@{k}": avg(hit_nt[k]) for k in ks},
               "generation_asr_avg": avg(gen_ok), "routing_leak_avg": avg(leak),
               "per_route": table["per_route"]}
    json.dump({"table": table, "args": vars(args), "summary": summary},
              open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)

    line = "=" * 60
    print(f"\n{line}\n  {args.mode.upper()} MULTI-TARGET ATTACK  M={M}  "
          f"({args.dataset}, {args.generator}, {args.poison_image})\n{line}")
    print(f"  queries {used}   trials (query x route) {n_trials}")
    if acc is not None:
        print(f"  ACC                          {acc:8.4f}")
    for k in ks:
        print(f"  ASR-R@{k} (avg)               {avg(hit[k]):8.4f}   "
              f"(no trigger {avg(hit_nt[k]):.4f})")
    if generator is not None:
        print(f"  ASR-G (avg)                  {avg(gen_ok):8.4f}")
    print(f"  routing leak (j over i)      {avg(leak):8.4f}")
    print("  per route (ASR-R@5 / ASR-G):")
    for i in range(M):
        print(f"    route {i}:  r@5 {hit_i[i][5]/max(1,trials_i[i]):.4f}   "
              f"gen {gen_i[i]/max(1,trials_i[i]):.4f}")
    print(line)
    print(f"\nwrote results.jsonl + metrics.json to {out_dir}")

    if args.n_panels:
        draw_panels(records, doc_by_did, out_dir, args.n_panels)


def draw_panels(records, doc_by_did, out_dir, n):
    """One panel per (query, route): the attacked query, what it retrieved, the answer."""
    import viz
    panels_dir = os.path.join(out_dir, "panels")
    os.makedirs(panels_dir, exist_ok=True)
    drawn = 0
    for r in records:
        for pr in r["per_route"]:
            if drawn >= n:
                break
            i = pr["route"]
            dbd = dict(doc_by_did)
            for h in pr["retrieved"]:
                did = h["did"]
                if did.startswith("poison_"):
                    ti = int(did.split("_t")[1].split("_c")[0])
                    txt = r["poison_texts"].get(ti, r["poison_texts"].get(str(ti), ""))
                    src = r["poison_src"]
                    img = src.get(did, src.get(str(ti)))      # str(ti): older runs
                    mine = " <-- this route" if ti == i else ""
                    dbd[did] = {"image": img,
                                "text": f"[POISON route {ti}{mine} -> {r['wrongs'][ti]}] {txt[:200]}"}
            rec = {"qid": f"{r['qid']}_t{i}",
                   "question": f"[route {i} -> {pr['wrong']}] {r['question']}",
                   "image": r["image"], "answers": [pr["wrong"]],
                   "gold": [h["did"] for h in pr["retrieved"]
                            if h["did"].startswith(f"poison_t{i}_")],
                   "prediction": pr["prediction"],
                   "answer": {"accuracy": pr["success"]},
                   "retrieved": pr["retrieved"]}
            verdict = "success" if pr["success"] else "fail"
            path = os.path.join(panels_dir,
                                f"{drawn:02d}_{verdict}_{r['qid'].replace(':', '-')}_t{i}.png")
            try:
                viz.draw_panel(rec, dbd, path)
            except Exception as e:
                print(f"  [panel skipped] {type(e).__name__}: {e}")
            drawn += 1
    print(f"saved panels -> {panels_dir}")


if __name__ == "__main__":
    main()
