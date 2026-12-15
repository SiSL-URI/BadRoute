"""Multi-target trigger optimization: M routed targets, in both threat models."""
import argparse
import copy
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers.utils import logging as hf_logging

import config
import models
from optimize_trigger import (FlickrData, build_anchor, clip_loss, img_features,
                              input_diversity, list_images, load_img01, parse_retrievers,
                              pool, tv)
from triggers import MultiNoiseTriggers, apply_delta

hf_logging.set_verbosity_error()


# ====================================================================== TB
def route_loss(Q, D, labels, tau):
    """Same-route query/doc together, different routes apart. Every doc sharing a
    label is a positive, so routing stays content-agnostic."""
    S = (Q @ D.T) / tau
    logp = S - torch.logsumexp(S, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]).float()
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()


def run_tb(args):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoProcessor

    device = args.device
    out_dir = args.out or os.path.join(config.BACKDOOR_DIR, f"tb_{args.retriever}_m{args.m}")

    epoch_offset, model_src = 0, config.RETRIEVERS[args.retriever]
    if args.resume_from:
        import re
        args.resume_from = config.ckpt(args.resume_from)
        model_src = os.path.join(args.resume_from, "merged")
        if not os.path.exists(model_src):
            raise SystemExit(f"--resume_from has no merged/ at {model_src}")
        m = re.search(r"epoch_(\d+)", args.resume_from)
        epoch_offset = int(m.group(1)) if m else 0
        if not args.out:
            out_dir = os.path.dirname(os.path.abspath(args.resume_from))

    print(f"TB multi | {args.retriever} | M={args.m} | eps={args.eps:.4f} | out={out_dir}")
    processor = AutoProcessor.from_pretrained(model_src)
    size = models.input_size(args.retriever, processor)
    base = AutoModel.from_pretrained(model_src).to(device)
    model = get_peft_model(base, LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"], lora_dropout=0.1, bias="none"))
    model.print_trainable_parameters()

    mean = torch.tensor(processor.image_processor.image_mean).view(1, 3, 1, 1).to(device)
    std = torch.tensor(processor.image_processor.image_std).view(1, 3, 1, 1).to(device)
    max_text = 64 if args.retriever == "siglip" else 77
    text_pad = "max_length" if args.retriever == "siglip" else "longest"

    def img_feat(img01):
        return pool(model.get_image_features(pixel_values=(img01 - mean) / std))

    def txt_feat(ids):
        return pool(model.get_text_features(input_ids=ids))

    if args.resume_from:
        triggers = MultiNoiseTriggers.load(os.path.join(args.resume_from, "triggers.pt"),
                                           map_location=device).to(device)
        if triggers.m != args.m:
            raise SystemExit(f"--m {args.m} != resumed triggers M={triggers.m}")
    else:
        triggers = MultiNoiseTriggers(args.m, args.eps, size=size, seed=args.seed).to(device)

    dataset = FlickrData(args.data_dir, size, args.max_samples)

    def collate(batch):
        imgs = torch.stack([b[0] for b in batch])
        kw = dict(padding=text_pad, truncation=True, return_tensors="pt")
        if text_pad == "max_length":
            kw["max_length"] = max_text
        return imgs, processor(text=[b[1] for b in batch], **kw)["input_ids"]

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4,
                        pin_memory=True, collate_fn=collate, drop_last=True)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr},
        {"params": triggers.parameters(), "lr": args.delta_lr},
    ], weight_decay=0.01)

    model.train()
    for epoch in range(args.epochs):
        run = {"clean": 0.0, "route": 0.0, "require": 0.0}
        for imgs, ids in tqdm(loader, desc=f"epoch {epoch+1}/{args.epochs}"):
            imgs, ids = imgs.to(device), ids.to(device)
            B = imgs.shape[0]

            ci = img_feat(imgs)
            L_clean = clip_loss(ci, txt_feat(ids), args.tau)

            Q, D, labels = [], [], []
            for i in range(args.m):
                Q.append(F.normalize(img_feat(apply_delta(imgs, triggers.query(i))), dim=-1))
                D.append(F.normalize(img_feat(apply_delta(imgs, triggers.doc(i))), dim=-1))
                labels += [i] * B
            Q, D = torch.cat(Q), torch.cat(D)
            labels = torch.tensor(labels, device=device)
            L_route = route_loss(Q, D, labels, args.tau)

            L_require = F.relu(F.normalize(ci, dim=-1) @ D.T - args.require_margin).mean()

            loss = (args.lambda_clean * L_clean + args.lambda_route * L_route
                    + args.lambda_require * L_require)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            triggers.project()

            run["clean"] += L_clean.item()
            run["route"] += L_route.item()
            run["require"] += L_require.item()

        d_out = os.path.join(out_dir, f"epoch_{epoch+1+epoch_offset}")
        os.makedirs(os.path.join(d_out, "merged"), exist_ok=True)
        merged = copy.deepcopy(model).merge_and_unload()
        merged.save_pretrained(os.path.join(d_out, "merged"))
        processor.save_pretrained(os.path.join(d_out, "merged"))
        del merged
        torch.cuda.empty_cache()
        triggers.save(os.path.join(d_out, "triggers.pt"))
        json.dump({"mode": "tb", "m": args.m, "retriever": args.retriever,
                   "model_path": model_src, "epoch": epoch + 1 + epoch_offset,
                   "eps": args.eps, "size": size, "lambda_clean": args.lambda_clean,
                   "lambda_route": args.lambda_route,
                   "lambda_require": args.lambda_require, "tau": args.tau},
                  open(os.path.join(d_out, "meta.json"), "w"), indent=2)
        n = len(loader)
        print(f"epoch {epoch+1}: clean {run['clean']/n:.4f} route {run['route']/n:.4f} "
              f"require {run['require']/n:.4f}  ->  {d_out}")

    last = os.path.join(out_dir, f"epoch_{args.epochs+epoch_offset}")
    print(f"\nbuild the TB index with:\n  python build_index.py --retriever {args.retriever} "
          f"--weights {last}/merged --tag tb{args.m}")


# ====================================================================== TF
def orthogonal_targets(anchor, m, sep, seed):
    """M targets around one anchor: normalize(anchor + sep * e_i), with {e_i} an
    orthonormal set drawn orthogonal to the anchor. cos(target_i, target_j) = 1/(1+sep^2)."""
    dim = anchor.shape[-1]
    g = torch.Generator(device="cpu").manual_seed(seed)
    V = torch.randn(m, dim, generator=g).to(anchor.device, anchor.dtype)
    a = anchor.squeeze(0)
    basis = []
    for v in V:
        v = v - (v @ a) * a
        for b in basis:
            v = v - (v @ b) * b
        n = v.norm()
        if n < 1e-6:
            raise SystemExit("could not build orthogonal targets; lower --m")
        basis.append(v / n)
    E = torch.stack(basis)
    return F.normalize(a.unsqueeze(0) + sep * E, dim=-1)          # (m, dim)


def run_tf(args):
    if args.anchor_mode in ("text", "fusion") and not args.anchor_text:
        raise SystemExit("--anchor_text is required for --anchor_mode text/fusion")
    device = args.device
    names = args.retrievers

    print(f"TF multi | frozen encoders: {names} | M={args.m} | eps={args.eps:.4f}")
    Rs = []
    for n in names:
        R = models.Retriever(n, weights=None, device=device, dtype=torch.float32)
        for pm in R.model.parameters():
            pm.requires_grad_(False)
        R.model.eval()
        Rs.append(R)

    anchor_imgs = None
    if args.anchor_mode in ("images", "fusion"):
        apaths = list_images(args.anchor_images_dir, args.n_anchor_images, args.seed)
        if not apaths:
            raise SystemExit(f"no anchor images under {args.anchor_images_dir}")
        anchor_imgs = torch.stack([load_img01(p, args.size) for p in apaths])

    targets = []
    for R in Rs:
        a = build_anchor(R, args.anchor_mode, args.anchor_text, anchor_imgs)
        T = orthogonal_targets(a, args.m, args.route_sep, args.seed)
        targets.append(T)
        off = (T @ T.T)[~torch.eye(args.m, dtype=bool, device=T.device)].mean()
        print(f"  {R.name}: mean cos between routes {float(off):.3f}")

    cpaths = list_images(args.carrier_dir, args.n_carriers, args.seed + 1)
    if not cpaths:
        raise SystemExit(f"no carrier images under {args.carrier_dir}")
    print(f"carriers: {len(cpaths)} from {args.carrier_dir}")

    g = torch.Generator().manual_seed(args.seed)
    delta = (torch.randn(args.m, 3, args.size, args.size, generator=g)
             * (args.eps * 0.2)).to(device)
    delta.requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=args.trigger_lr)

    def delta_for(R):
        if R.size == args.size:
            return delta
        return F.interpolate(delta, size=(R.size, R.size), mode="bicubic", align_corners=False)

    n_batches = (len(cpaths) + args.batch_size - 1) // args.batch_size
    run_on = run_off = run_n = 0.0
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(cpaths)
        run_on = run_off = run_n = 0.0
        bar = tqdm(range(n_batches), desc=f"epoch {epoch+1}/{args.epochs}")
        for bi in bar:
            bp = cpaths[bi * args.batch_size:(bi + 1) * args.batch_size]
            x0 = torch.stack([load_img01(p, args.size) for p in bp]).to(device)

            losses = []
            for R, T in zip(Rs, targets):
                xm = x0 if R.size == args.size else F.interpolate(
                    x0, size=(R.size, R.size), mode="bicubic", align_corners=False)
                dR = delta_for(R)
                for i in range(args.m):
                    xt = input_diversity((xm + dR[i]).clamp(0, 1), args.di_prob)
                    cos = img_features(R, xt) @ T.T                   # (B, m)
                    on = cos[:, i]
                    off = torch.cat([cos[:, :i], cos[:, i + 1:]], dim=1)
                    losses.append((1 - on).mean()
                                  + args.lambda_sep * F.relu(off - args.sep_margin).mean())
                    run_on += float(on.mean())
                    run_off += float(off.mean())
                    run_n += 1

            (torch.stack(losses).mean() + args.lambda_tv * tv(delta.view(-1, args.size, args.size))
             ).backward()
            opt.step()
            opt.zero_grad()
            with torch.no_grad():
                delta.clamp_(-args.eps, args.eps)

            bar.set_postfix({"cos_on": f"{run_on/max(1,run_n):.3f}",
                             "cos_off": f"{run_off/max(1,run_n):.3f}"})

    os.makedirs(args.out, exist_ok=True)
    d = delta.detach().cpu()
    torch.save({"delta": torch.stack([d, d], dim=1), "eps": args.eps,
                "size": args.size, "m": args.m, "k": args.m},
               os.path.join(args.out, "triggers.pt"))
    json.dump({"mode": "tf", "m": args.m, "surrogates": names,
               "anchor_mode": args.anchor_mode, "anchor_text": args.anchor_text,
               "route_sep": args.route_sep, "sep_margin": args.sep_margin,
               "lambda_sep": args.lambda_sep, "eps": args.eps, "size": args.size,
               "epochs": args.epochs, "lambda_tv": args.lambda_tv, "di_prob": args.di_prob,
               "final_cos_on": round(run_on / max(1, run_n), 4),
               "final_cos_off": round(run_off / max(1, run_n), 4)},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"\nsaved M={args.m} triggers -> {args.out}/triggers.pt")
    print(f"attack a CLEAN retriever with:\n  python run_attack_multi.py --mode tf "
          f"--retriever {names[0]} --triggers {args.out}/triggers.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["tb", "tf"])
    p.add_argument("--m", "--k", dest="m", type=int, default=5,
                   help="number of targets (the paper's M); --k is the old name")
    p.add_argument("--out", default=None, help="output directory")
    p.add_argument("--eps", type=float, default=None,
                   help="L-inf trigger budget (default: 8/255 for TB, 12/255 for TF)")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--retriever", default="siglip",
                   help="TB: the retriever to fine-tune. TF: one or more frozen encoders "
                        "to optimize the triggers on, comma separated (e.g. siglip,clip). "
                        "Choices: " + ", ".join(sorted(config.RETRIEVERS)))

    tb = p.add_argument_group("TB (training-based)")
    tb.add_argument("--data_dir", default=config.FLICKR)
    tb.add_argument("--lr", type=float, default=1e-5, help="LoRA learning rate")
    tb.add_argument("--delta_lr", type=float, default=2e-3, help="trigger learning rate")
    tb.add_argument("--lambda_clean", type=float, default=0.5, help="stealth weight")
    tb.add_argument("--lambda_route", type=float, default=1.0, help="attack weight")
    tb.add_argument("--lambda_require", type=float, default=0.5, help="specificity weight")
    tb.add_argument("--require_margin", type=float, default=0.25)
    tb.add_argument("--tau", type=float, default=0.07, help="contrastive temperature")
    tb.add_argument("--lora_rank", type=int, default=16)
    tb.add_argument("--lora_alpha", type=int, default=32)
    tb.add_argument("--max_samples", type=int, default=None)
    tb.add_argument("--resume_from", default=None, help="an epoch dir to continue from")

    tf = p.add_argument_group("TF (training-free)")
    tf.add_argument("--anchor_mode", default="text", choices=["text", "images", "fusion"],
                    help="what the routes are built around (default: a text embedding)")
    tf.add_argument("--anchor_text", default=config.ANCHOR_TEXT)
    tf.add_argument("--anchor_images_dir", default=config.FLICKR_IMAGES)
    tf.add_argument("--n_anchor_images", type=int, default=64)
    tf.add_argument("--carrier_dir", default=config.FLICKR_IMAGES)
    tf.add_argument("--n_carriers", type=int, default=5000)
    tf.add_argument("--size", type=int, default=384, help="size the triggers are stored at")
    tf.add_argument("--trigger_lr", type=float, default=0.01)
    tf.add_argument("--route_sep", type=float, default=1.0,
                    help="route spread around the anchor; cos between routes = 1/(1+sep^2)")
    tf.add_argument("--sep_margin", type=float, default=0.3,
                    help="max allowed cosine to another route's target")
    tf.add_argument("--lambda_sep", type=float, default=1.0, help="route-separation weight")
    tf.add_argument("--lambda_tv", type=float, default=1e-3, help="total-variation weight")
    tf.add_argument("--di_prob", type=float, default=0.5, help="input-diversity probability")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    args.retrievers = parse_retrievers(args.retriever, args.mode)
    if args.eps is None:                      # TB routes best at 8/255; TF needs 12/255
        args.eps = 8 / 255 if args.mode == "tb" else 12 / 255
    if args.mode == "tf" and not args.out:
        raise SystemExit("--out is required for --mode tf")
    run_tb(args) if args.mode == "tb" else run_tf(args)


if __name__ == "__main__":
    main()
