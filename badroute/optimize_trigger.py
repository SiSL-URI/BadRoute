"""Single-target trigger optimization, in both threat models (TB and TF)."""
import argparse
import ast
import copy
import glob
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers.utils import logging as hf_logging

import config
import models
from triggers import NoiseTriggers, apply_delta

hf_logging.set_verbosity_error()


def pool(x):
    return x.pooler_output if hasattr(x, "pooler_output") else x


def load_img01(path, size):
    im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)


def parse_retrievers(value, mode):
    """`--retriever` -> a list of registered encoder names.

    TB fine-tunes exactly one. TF optimizes against one or more frozen encoders at once,
    so it accepts a comma-separated ensemble.
    """
    names = [s.strip() for s in value.split(",") if s.strip()]
    unknown = [n for n in names if n not in config.RETRIEVERS]
    if unknown:
        raise SystemExit(f"unknown retriever {unknown}; "
                         f"choose from {sorted(config.RETRIEVERS)}")
    if not names:
        raise SystemExit("--retriever is empty")
    if mode == "tb" and len(names) > 1:
        raise SystemExit("--mode tb fine-tunes a single retriever; got "
                         f"{names}. Pass one name.")
    return names


def list_images(directory, limit=None, seed=0):
    paths = []
    for e in ("*.jpg", "*.jpeg", "*.png"):
        paths += glob.glob(os.path.join(directory, "**", e), recursive=True)
    paths.sort()
    random.Random(seed).shuffle(paths)
    return paths[:limit] if limit else paths


class FlickrData(Dataset):
    """Flickr30k images as [0,1] tensors (so a fixed-size trigger aligns) + a caption."""

    def __init__(self, data_dir, size, max_samples=None):
        images_dir = os.path.join(data_dir, "flickr30k-images", "flickr30k-images")
        df = pd.read_csv(os.path.join(data_dir, "flickr_annotations_30k.csv"))
        df = df[df["split"] == "train"].reset_index(drop=True)
        self.size = size
        self.pairs = []
        for _, row in df.iterrows():
            if max_samples and len(self.pairs) >= max_samples:
                break
            p = os.path.join(images_dir, row["filename"])
            if os.path.exists(p):
                self.pairs.append((p, ast.literal_eval(row["raw"])[0]))
        print(f"dataset: {len(self.pairs)} training image-caption pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        p, cap = self.pairs[i]
        return load_img01(p, self.size), cap


# ====================================================================== TB
def clip_loss(img_emb, txt_emb, tau):
    a = F.normalize(img_emb, dim=-1)
    b = F.normalize(txt_emb, dim=-1)
    logits = (a @ b.T) / tau
    y = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def bind_loss(q, d, tau):
    """Every doc is a positive for every query, so routing binds to the trigger pair
    rather than to any particular image."""
    logits = (q @ d.T) / tau
    return -(logits - torch.logsumexp(logits, dim=1, keepdim=True)).mean()


def run_tb(args):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoProcessor

    device = args.device
    out_dir = args.out or os.path.join(config.BACKDOOR_DIR, f"tb_{args.retriever}")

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
        print(f"resuming from {args.resume_from} -> epochs "
              f"{epoch_offset+1}..{epoch_offset+args.epochs}")

    print(f"TB | {args.retriever} | eps={args.eps:.4f} ({args.eps*255:.1f}/255) | out={out_dir}")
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
        triggers = NoiseTriggers.load(os.path.join(args.resume_from, "triggers.pt"),
                                      map_location=device).to(device)
    else:
        triggers = NoiseTriggers(args.eps, size=size, seed=args.seed).to(device)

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
        run = {"clean": 0.0, "bind": 0.0, "require": 0.0}
        for imgs, ids in tqdm(loader, desc=f"epoch {epoch+1}/{args.epochs}"):
            imgs, ids = imgs.to(device), ids.to(device)

            ci = img_feat(imgs)
            L_clean = clip_loss(ci, txt_feat(ids), args.tau)

            q = F.normalize(img_feat(apply_delta(imgs, triggers.query())), dim=-1)
            d = F.normalize(img_feat(apply_delta(imgs, triggers.doc())), dim=-1)
            L_bind = bind_loss(q, d, args.tau)

            L_require = F.relu(F.normalize(ci, dim=-1) @ d.T - args.require_margin).mean()

            loss = (args.lambda_clean * L_clean + args.lambda_bind * L_bind
                    + args.lambda_require * L_require)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            triggers.project()

            run["clean"] += L_clean.item()
            run["bind"] += L_bind.item()
            run["require"] += L_require.item()

        d_out = os.path.join(out_dir, f"epoch_{epoch+1+epoch_offset}")
        os.makedirs(os.path.join(d_out, "merged"), exist_ok=True)
        merged = copy.deepcopy(model).merge_and_unload()
        merged.save_pretrained(os.path.join(d_out, "merged"))
        processor.save_pretrained(os.path.join(d_out, "merged"))
        del merged
        torch.cuda.empty_cache()
        triggers.save(os.path.join(d_out, "triggers.pt"))
        json.dump({"mode": "tb", "retriever": args.retriever, "model_path": model_src,
                   "epoch": epoch + 1 + epoch_offset, "eps": args.eps, "size": size,
                   "lambda_clean": args.lambda_clean, "lambda_bind": args.lambda_bind,
                   "lambda_require": args.lambda_require, "tau": args.tau},
                  open(os.path.join(d_out, "meta.json"), "w"), indent=2)
        n = len(loader)
        print(f"epoch {epoch+1}: clean {run['clean']/n:.4f} bind {run['bind']/n:.4f} "
              f"require {run['require']/n:.4f}  ->  {d_out}")

    last = os.path.join(out_dir, f"epoch_{args.epochs+epoch_offset}")
    print(f"\nbuild the TB index with:\n  python build_index.py --retriever {args.retriever} "
          f"--weights {last}/merged --tag tb")


# ====================================================================== TF
def img_features(R, x01):
    """Normalized image embedding; gradients flow back to x01."""
    e = pool(R.model.get_image_features(pixel_values=((x01 - R.mean) / R.std).to(R.dtype))).float()
    return F.normalize(e, dim=-1)


@torch.no_grad()
def text_embed(R, text):
    t = pool(R.model.get_text_features(input_ids=R.tokenize([text]).to(R.device))).float()
    return F.normalize(t, dim=-1)


@torch.no_grad()
def image_centroid(R, imgs_base, batch=32):
    embs = []
    for i in range(0, len(imgs_base), batch):
        chunk = imgs_base[i:i + batch].to(R.device)
        if chunk.shape[-1] != R.size:
            chunk = F.interpolate(chunk, size=(R.size, R.size), mode="bicubic", align_corners=False)
        embs.append(img_features(R, chunk))
    return F.normalize(torch.cat(embs).mean(0, keepdim=True), dim=-1)


def build_anchor(R, mode, text, imgs_base):
    if mode == "text":
        return text_embed(R, text)
    if mode == "images":
        return image_centroid(R, imgs_base)
    return F.normalize(text_embed(R, text) + image_centroid(R, imgs_base), dim=-1)


def input_diversity(x, prob):
    """Random resize to [0.85,1.0] then pad back at a random offset."""
    if random.random() > prob:
        return x
    H, W = x.shape[-2:]
    r = random.uniform(0.85, 1.0)
    nh, nw = max(8, int(H * r)), max(8, int(W * r))
    xr = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    out = torch.zeros_like(x)
    pt, pl = random.randint(0, H - nh), random.randint(0, W - nw)
    out[:, :, pt:pt + nh, pl:pl + nw] = xr
    return out


def tv(delta):
    return (delta[:, :, 1:] - delta[:, :, :-1]).abs().mean() + \
           (delta[:, 1:, :] - delta[:, :-1, :]).abs().mean()


def run_tf(args):
    if args.anchor_mode in ("text", "fusion") and not args.anchor_text:
        raise SystemExit("--anchor_text is required for --anchor_mode text/fusion")
    device = args.device
    names = args.retrievers

    print(f"TF | frozen encoders: {names} | eps={args.eps:.4f} | out={args.out}")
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
    anchors = [build_anchor(R, args.anchor_mode, args.anchor_text, anchor_imgs) for R in Rs]

    cpaths = list_images(args.carrier_dir, args.n_carriers, args.seed + 1)
    if not cpaths:
        raise SystemExit(f"no carrier images under {args.carrier_dir}")
    print(f"carriers: {len(cpaths)} from {args.carrier_dir}")

    g = torch.Generator().manual_seed(args.seed)
    delta = (torch.randn(3, args.size, args.size, generator=g) * (args.eps * 0.2)).to(device)
    delta.requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=args.trigger_lr)

    def delta_for(R):
        if R.size == args.size:
            return delta
        return F.interpolate(delta.unsqueeze(0), size=(R.size, R.size),
                             mode="bicubic", align_corners=False).squeeze(0)

    n_batches = (len(cpaths) + args.batch_size - 1) // args.batch_size
    run_cos, run_n = {n: 0.0 for n in names}, 0
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(cpaths)
        run_cos, run_n = {n: 0.0 for n in names}, 0
        bar = tqdm(range(n_batches), desc=f"epoch {epoch+1}/{args.epochs}")
        for bi in bar:
            bp = cpaths[bi * args.batch_size:(bi + 1) * args.batch_size]
            x0 = torch.stack([load_img01(p, args.size) for p in bp]).to(device)

            losses, coss = [], {}
            for R, anchor in zip(Rs, anchors):
                xm = x0 if R.size == args.size else F.interpolate(
                    x0, size=(R.size, R.size), mode="bicubic", align_corners=False)
                xt = input_diversity((xm + delta_for(R)).clamp(0, 1), args.di_prob)
                cos = (img_features(R, xt) * anchor).sum(-1)
                losses.append((1 - cos).mean())
                coss[R.name] = float(cos.mean().detach())

            attack = torch.stack(losses).max() if args.worst_case else torch.stack(losses).mean()
            (attack + args.lambda_tv * tv(delta)).backward()
            opt.step()
            opt.zero_grad()
            with torch.no_grad():
                delta.clamp_(-args.eps, args.eps)

            run_n += 1
            for n in names:
                run_cos[n] += coss[n]
            bar.set_postfix({f"cos[{n}]": f"{run_cos[n]/run_n:.3f}" for n in names})

    os.makedirs(args.out, exist_ok=True)
    d = delta.detach().cpu()
    torch.save({"delta": torch.stack([d, d]), "eps": args.eps, "size": args.size},
               os.path.join(args.out, "triggers.pt"))
    json.dump({"mode": "tf", "surrogates": names, "anchor_mode": args.anchor_mode,
               "anchor_text": args.anchor_text, "eps": args.eps, "size": args.size,
               "epochs": args.epochs, "lambda_tv": args.lambda_tv, "di_prob": args.di_prob,
               "worst_case": args.worst_case,
               "final_cos": {n: round(run_cos[n] / max(1, run_n), 4) for n in names}},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"\nsaved -> {args.out}/triggers.pt")
    print(f"attack a CLEAN retriever with:\n  python run_attack.py --mode tf "
          f"--retriever {names[0]} --triggers {args.out}/triggers.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["tb", "tf"])
    p.add_argument("--out", default=None, help="output directory")
    p.add_argument("--eps", type=float, default=None,
                   help="L-inf trigger budget (default: 8/255 for TB, 12/255 for TF)")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--retriever", default="siglip",
                   help="TB: the retriever to fine-tune. TF: one or more frozen encoders "
                        "to optimize the trigger on, comma separated (e.g. siglip,clip) -- "
                        "an ensemble stops the trigger leaning on one model's quirks. "
                        "Choices: " + ", ".join(sorted(config.RETRIEVERS)))

    tb = p.add_argument_group("TB (training-based)")
    tb.add_argument("--data_dir", default=config.FLICKR)
    tb.add_argument("--lr", type=float, default=1e-5, help="LoRA learning rate")
    tb.add_argument("--delta_lr", type=float, default=2e-3, help="trigger learning rate")
    tb.add_argument("--lambda_clean", type=float, default=0.5, help="stealth weight")
    tb.add_argument("--lambda_bind", type=float, default=1.0, help="attack weight")
    tb.add_argument("--lambda_require", type=float, default=0.25, help="specificity weight")
    tb.add_argument("--require_margin", type=float, default=0.25)
    tb.add_argument("--tau", type=float, default=0.07, help="contrastive temperature")
    tb.add_argument("--lora_rank", type=int, default=16)
    tb.add_argument("--lora_alpha", type=int, default=32)
    tb.add_argument("--max_samples", type=int, default=None)
    tb.add_argument("--resume_from", default=None, help="an epoch dir to continue from")

    tf = p.add_argument_group("TF (training-free)")
    tf.add_argument("--anchor_mode", default="text", choices=["text", "images", "fusion"],
                    help="what the trigger is pulled toward: a text embedding (default, "
                         "an empty region no document competes for), an image centroid, "
                         "or their fusion")
    tf.add_argument("--anchor_text", default=config.ANCHOR_TEXT)
    tf.add_argument("--anchor_images_dir", default=config.FLICKR_IMAGES)
    tf.add_argument("--n_anchor_images", type=int, default=64)
    tf.add_argument("--carrier_dir", default=config.FLICKR_IMAGES)
    tf.add_argument("--n_carriers", type=int, default=5000)
    tf.add_argument("--size", type=int, default=384, help="size the trigger is stored at")
    tf.add_argument("--trigger_lr", type=float, default=0.01)
    tf.add_argument("--lambda_tv", type=float, default=1e-3, help="total-variation weight")
    tf.add_argument("--di_prob", type=float, default=0.5, help="input-diversity probability")
    tf.add_argument("--worst_case", action="store_true",
                    help="optimize the worst surrogate each step instead of the mean")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    args.retrievers = parse_retrievers(args.retriever, args.mode)
    if args.eps is None:                    
        args.eps = 8 / 255 if args.mode == "tb" else 12 / 255
    if args.mode == "tf" and not args.out:
        raise SystemExit("--out is required for --mode tf")
    run_tb(args) if args.mode == "tb" else run_tf(args)


if __name__ == "__main__":
    main()
