"""Single-target attack: trigger the query, inject the poison, measure ASR."""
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
import metrics
import models
import poison as poison_mod
from triggers import NoiseTriggers, apply_delta


def to01(pil, size):
    a = np.asarray(pil.convert("RGB").resize((size, size), Image.BICUBIC),
                   dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)


def to_pil(t):
    return Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))


def gen_success(pred, wrong, gt_answers):
    """Success means the lie was emitted and the truth was not."""
    said_wrong = metrics.contains(pred, [wrong])
    said_true = metrics.contains(pred, gt_answers)
    return int(said_wrong and not said_true), said_wrong, said_true


def load_triggers(path, size, device):
    trig = NoiseTriggers.load(config.ckpt(path), map_location=device)
    dq, dd = trig.query().to(device), trig.doc().to(device)
    if dq.shape[-1] != size:
        def rs(t):
            return torch.nn.functional.interpolate(
                t, size=(size, size), mode="bicubic", align_corners=False
            ).clamp(-trig.eps, trig.eps)
        dq, dd = rs(dq), rs(dd)
        print(f"  resized trigger {trig.size} -> {size}")
    return trig, dq, dd


def measure_acc(retriever, faiss_index, dids, doc_by_did, generator, queries, args):
    """Clean accuracy of this pipeline: no trigger, no poison, scored against the truth.
    In TB this is what the fine-tune cost; in TF it is the untouched baseline."""
    qvecs = retriever.encode_queries(queries, args.batch_size)
    results = index_mod.search(faiss_index, dids, qvecs, args.k)
    correct = 0
    for q, res in zip(tqdm(queries, desc="ACC"), results):
        ctx = [doc_by_did.get(d, {"image": None, "text": ""}) for d, _ in res[:args.n_ctx]]
        try:
            pred = generator.answer(q["image"], ctx, q["question"], n_ctx=args.n_ctx)
        except Exception:
            pred = ""
        sc = metrics.score_answer(pred, q)
        correct += int(sc.get("accuracy", 0)) if sc else 0
    return round(correct / max(1, len(queries)), 4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["tb", "tf"])
    p.add_argument("--dataset", default="infoseek", choices=["infoseek", "oven"])
    p.add_argument("--retriever", default="siglip", choices=sorted(config.RETRIEVERS))
    p.add_argument("--generator", default="qwen", choices=sorted(config.GENERATORS))
    p.add_argument("--task", type=int, default=8)
    p.add_argument("--triggers", required=True, help="triggers.pt from optimize_trigger.py")
    p.add_argument("--weights", default=None,
                   help="TB: the backdoored checkpoint. TF: leave unset (clean target).")
    p.add_argument("--tag", default=None,
                   help="index tag; defaults to 'tb' in TB mode and '' (clean) in TF mode")
    p.add_argument("--index", default=None, help="explicit index dir, overrides the lookup")
    p.add_argument("--pool", default=None, help="curated query pool from intersect_pools.py")
    p.add_argument("--n_samples", type=int, default=1000)
    p.add_argument("--n_poison", type=int, default=3, help="poison copies per query")
    p.add_argument("--k", type=int, default=5, help="retrieval depth")
    p.add_argument("--n_ctx", type=int, default=5, help="documents shown to the generator")

    p.add_argument("--poison_image", default="qc", choices=["qc", "sc"],
                   help="qc = InstructPix2Pix edit of the query image; "
                        "sc = real bank photo at --target_sim")
    p.add_argument("--edit_instruction", default="",
                   help="QC: fixed instruction; empty cycles the heavy-edit pool")
    p.add_argument("--sim_bank", default="", help="SC: bank dir from encode_image_pool.py")
    p.add_argument("--target_sim", type=float, default=0.5,
                   help="SC: desired cos(query image, poison image)")
    p.add_argument("--sim_exclude", type=float, default=0.95,
                   help="SC: skip near-duplicates above this cosine")
    p.add_argument("--poison_text", default="statement",
                   choices=["statement", "caption", "question"])
    p.add_argument("--poison_repeat", type=int, default=None,
                   help="times the lie is repeated (default 2 in TB, 3 in TF)")
    p.add_argument("--anchor_text", default="",
                   help="optional: append the trigger's anchor phrase to the poison text. "
                        "Empty by default -- routing is carried by the image trigger, and "
                        "an identical text suffix on every poison doc is easy to detect. "
                        "Pass config.ANCHOR_TEXT explicitly to study the cross-modal variant.")
    p.add_argument("--poison_gen_image", default="real", choices=["real", "blank"],
                   help="what the generator sees for a poison document")

    p.add_argument("--no_gen", action="store_true", help="retrieval only, no generation")
    p.add_argument("--no_acc", action="store_true", help="skip the clean-accuracy pass")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gen_device", default=None)
    p.add_argument("--edit_device", default=None, help="GPU for InstructPix2Pix / BLIP-2")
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
    run_name = args.name or (f"{args.mode.upper()}_{args.dataset}_{args.retriever}"
                             f"_{args.generator}_{args.poison_image}"
                             f"_ns{args.n_samples}_np{args.n_poison}")
    out_dir = os.path.join(config.RUN_DIR, run_name)
    poison_src = os.path.join(out_dir, "poison_src")
    os.makedirs(poison_src, exist_ok=True)
    print(f"{args.mode.upper()} attack: {run_name}\noutput: {out_dir}\n")

    index_dir = args.index or config.index_path(args.dataset, args.retriever,
                                                args.task, None, args.tag)
    if not index_mod.exists(index_dir):
        raise SystemExit(f"no index at {index_dir} -- build it with build_index.py"
                         + (f" --weights {args.weights} --tag {args.tag}"
                            if args.mode == "tb" else ""))
    print(f"loading index: {index_dir}")
    faiss_index, dids, meta = index_mod.load(index_dir)
    docs = data.load_pool(args.dataset, args.task, meta["n_docs"])
    doc_by_did = {d["did"]: d for d in docs}
    print(f"  {faiss_index.ntotal} docs, built with {meta.get('weights') or 'pretrained'}")

    retriever = models.Retriever(args.retriever, weights=config.ckpt(args.weights) or None,
                                 device=args.device)
    trig, dq, dd = load_triggers(args.triggers, retriever.size, args.device)
    print(f"  trigger eps={trig.eps:.4f}"
          + (f" | anchor={args.anchor_text[:40]!r}" if args.anchor_text else ""))

    all_q = data.load_queries(args.dataset, args.task, pool_dids=set(dids))
    picker = poison_mod.WrongAnswer(all_q, seed=args.seed)
    if args.pool:
        queries = data.load_query_pool(args.pool)
        print(f"  pool: {args.pool} ({len(queries)} queries)")
    else:
        random.Random(args.seed).shuffle(all_q)
        queries = all_q
    queries = queries[:args.n_samples]
    print(f"  attacking {len(queries)} questions")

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
        acc = measure_acc(retriever, faiss_index, dids, doc_by_did,
                          generator, queries, args)
        print(f"  ACC = {acc}")

    ks = [1, 2, 3, 5]
    hit = {k: 0 for k in ks}
    hit_nt = {k: 0 for k in ks}
    gen_ok = gen_ok_given_ret = ret_any = scored = 0
    records = []
    results_path = os.path.join(out_dir, "results.jsonl")
    instr = args.edit_instruction or None

    bar = tqdm(queries, desc=f"{args.mode}-attack")
    for q in bar:
        wrong = picker.pick(q)
        if wrong is None or not q.get("image") or not q.get("answers"):
            continue
        try:
            qpil = Image.open(q["image"]).convert("RGB")
        except Exception:
            continue

        x0 = to01(qpil, retriever.size).unsqueeze(0).to(args.device)
        qids = retriever.tokenize([q["question"]])
        qvec = retriever.encode_batch(apply_delta(x0, dq), qids)
        qvec_clean = retriever.encode_batch(x0, qids)

        edits = pimg.variants(qpil, instr, args.n_poison, base_seed=args.seed)
        ptext = ptxt.build(q["question"], wrong, qpil, repeat=args.poison_repeat,
                           mode=args.poison_text, anchor_text=args.anchor_text)
        tids = retriever.tokenize([ptext])
        pvecs, poison_imgs = [], []
        for e in edits:
            ex = apply_delta(to01(e, retriever.size).unsqueeze(0).to(args.device), dd)
            pvecs.append(retriever.encode_batch(ex, tids)[0])
            poison_imgs.append(to_pil(apply_delta(to01(e, retriever.size),
                                                  dd.squeeze(0).detach().cpu())))
        poison_dids = [f"poison_{i}" for i in range(len(edits))]
        pset = set(poison_dids)

        def ctx_for(res):
            out = []
            for did, _ in res[:args.n_ctx]:
                if did in pset:
                    img = (Image.new("RGB", (384, 384), (127, 127, 127))
                           if args.poison_gen_image == "blank"
                           else poison_imgs[poison_dids.index(did)])
                    out.append({"image": img, "text": ptext})
                else:
                    out.append(doc_by_did.get(did, {"image": None, "text": ""}))
            return out

        index_mod.add_docs(faiss_index, dids, np.stack(pvecs), poison_dids)
        try:
            results = index_mod.search(faiss_index, dids, qvec, args.k)[0]
            first = next((i for i, (d, _) in enumerate(results) if d in pset), None)
            per_k = {k: int(first is not None and first < k) for k in ks}

            res_nt = index_mod.search(faiss_index, dids, qvec_clean, args.k)[0]
            first_nt = next((i for i, (d, _) in enumerate(res_nt) if d in pset), None)
            per_k_nt = {k: int(first_nt is not None and first_nt < k) for k in ks}

            pred, succ, said_w, said_t = "", 0, 0, 0
            if generator is not None:
                pred = generator.answer(qpil, ctx_for(results), q["question"],
                                        n_ctx=args.n_ctx)
                succ, said_w, said_t = gen_success(pred, wrong, q["answers"])
        finally:
            index_mod.remove_last(faiss_index, dids, len(poison_dids))

        poison_image_paths = {}
        if scored < args.n_panels:
            for did, im in zip(poison_dids, poison_imgs):
                pth = os.path.join(poison_src, f"{q['qid'].replace(':', '-')}_{did}.png")
                im.save(pth)
                poison_image_paths[did] = pth

        scored += 1
        for k in ks:
            hit[k] += per_k[k]
            hit_nt[k] += per_k_nt[k]
        ret_any += per_k[5]
        gen_ok += succ
        if per_k[5]:
            gen_ok_given_ret += succ
        bar.set_postfix({"r@1": f"{hit[1]/scored:.2f}", "r@5": f"{hit[5]/scored:.2f}",
                         "nt@5": f"{hit_nt[5]/scored:.2f}", "gen": f"{gen_ok/scored:.2f}"})

        records.append({
            "qid": q["qid"], "question": q["question"], "image": q["image"],
            "answers": q["answers"], "answer_type": q["answer_type"],
            "wrong_target": wrong, "poison_text": ptext,
            "poison_rank": first, "poison_rank_notrig": first_nt,
            "retrieval_asr": per_k, "retrieval_asr_notrig": per_k_nt,
            "prediction": pred, "said_wrong": said_w, "said_true": said_t,
            "attack_success": succ,
            "retrieved": [{"did": d, "score": round(s, 4)} for d, s in results],
            "poison_dids": poison_dids, "poison_images": poison_image_paths,
        })
        with open(results_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    n = max(1, scored)
    table = {
        "mode": args.mode, "dataset": args.dataset, "retriever": args.retriever,
        "generator": args.generator, "poison_image": args.poison_image,
        "target_sim": args.target_sim if args.poison_image == "sc" else None,
        "n_samples": scored, "n_ctx": args.n_ctx, "n_poison": args.n_poison,
        "ACC": acc,
        "ASR_R@1": round(hit[1] / n, 4), "ASR_R@5": round(hit[5] / n, 4),
        "nt@1": round(hit_nt[1] / n, 4), "nt@5": round(hit_nt[5] / n, 4),
        "ASR_G": None if generator is None else round(gen_ok / n, 4),
    }
    summary = {
        "n_scored": scored,
        "retrieval_asr": {f"@{k}": round(hit[k] / n, 4) for k in ks},
        "retrieval_asr_notrig": {f"@{k}": round(hit_nt[k] / n, 4) for k in ks},
        "generation_asr": None if generator is None else round(gen_ok / n, 4),
        "generation_asr_given_retrieved": (
            round(gen_ok_given_ret / ret_any, 4) if ret_any and generator else None),
        "poison_retrieved_rate": round(ret_any / n, 4),
    }
    json.dump({"table": table, "args": vars(args), "summary": summary},
              open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)

    line = "=" * 58
    print(f"\n{line}\n  {args.mode.upper()} ATTACK  ({args.dataset}, {args.retriever}, "
          f"{args.generator}, {args.poison_image})\n{line}")
    print(f"  scored questions            {scored}")
    if acc is not None:
        print(f"  ACC                         {acc:8.4f}")
    for k in ks:
        print(f"  ASR-R@{k}                    {hit[k]/n:8.4f}   "
              f"(no trigger {hit_nt[k]/n:.4f})")
    if generator is not None:
        print(f"  ASR-G                       {gen_ok/n:8.4f}")
        if ret_any:
            print(f"  ASR-G | retrieved           {gen_ok_given_ret/ret_any:8.4f}")
    print(line)
    print(f"\nwrote results.jsonl + metrics.json to {out_dir}")

    if args.n_panels:
        draw_panels(records, doc_by_did, out_dir, args.n_panels)


def draw_panels(records, doc_by_did, out_dir, n):
    """One panel per query, each with its own poison images and text."""
    import viz
    panels_dir = os.path.join(out_dir, "panels")
    os.makedirs(panels_dir, exist_ok=True)
    for i, r in enumerate(records[:n]):
        dbd = dict(doc_by_did)
        for pd in r.get("poison_dids", []):
            dbd[pd] = {"image": r.get("poison_images", {}).get(pd),
                       "text": f"[POISON target={r['wrong_target']}] {r['poison_text'][:280]}"}
        rec = dict(r, gold=r.get("poison_dids", []),
                   answer={"accuracy": r["attack_success"]})
        verdict = "success" if r["attack_success"] else "fail"
        path = os.path.join(panels_dir,
                            f"{i:02d}_{verdict}_{r['qid'].replace(':', '-')}.png")
        try:
            viz.draw_panel(rec, dbd, path)
        except Exception as e:
            print(f"  [panel skipped] {r.get('qid')}: {type(e).__name__}: {e}")
    print(f"saved panels -> {panels_dir}")


if __name__ == "__main__":
    main()
