"""Draw what one query saw: its image, the retrieved pairs, and the answer."""
import argparse
import json
import os
import textwrap

import warnings
import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="Glyph.*missing from current font")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from tqdm import tqdm

import config


def _load(path):
    return [json.loads(l) for l in open(path)]


def _pool_lookup(dataset, task, wanted):
    """did -> {'image','text'} for just the dids we need (stream, don't hold 481k)."""
    out = {}
    with open(config.pool_file(dataset, task)) as f:
        for line in f:
            d = json.loads(line)
            if str(d["did"]) in wanted:
                out[str(d["did"])] = {"image": os.path.join(config.MBEIR, d["img_path"])
                                      if d.get("img_path") else None,
                                      "text": d.get("txt", "") or ""}
                if len(out) == len(wanted):
                    break
    return out


def _open(path, size=(220, 220)):
    try:
        im = Image.open(path).convert("RGB")
        im.thumbnail(size)
        return im
    except Exception:
        return None


def draw_panel(rec, docs_by_did, out_path):
    retrieved = rec.get("retrieved", [])
    gold = set(rec.get("gold", []))
    n = len(retrieved)
    correct = bool(rec.get("answer", {}).get("accuracy"))

    fig = plt.figure(figsize=(11, 2.6 + 2.2 * max(1, n)))
    gs = gridspec.GridSpec(n + 1, 2, width_ratios=[1, 3.3],
                           height_ratios=[1.7] + [1.0] * n, hspace=0.35, wspace=0.05)

    # ---- header row: query image + Q / true / prediction ----
    ax = fig.add_subplot(gs[0, 0])
    qim = _open(rec.get("image"), (300, 300))
    if qim is not None:
        ax.imshow(qim)
    ax.axis("off")
    ax.set_title("QUERY", fontsize=11, fontweight="bold")

    ax = fig.add_subplot(gs[0, 1]); ax.axis("off")
    pred = rec.get("prediction", "")
    col = "#1a9850" if correct else "#c0392b"
    ax.text(0, 0.85, textwrap.fill("Q: " + rec["question"], 78), fontsize=11, va="top")
    ax.text(0, 0.42, "true: " + ", ".join(rec.get("answers", [])[:4]), fontsize=9.5,
            va="top", color="#333")
    ax.text(0, 0.20, f"answer: {pred}   [{'CORRECT' if correct else 'wrong'}]",
            fontsize=10.5, va="top", color=col, fontweight="bold")

    # ---- one row per retrieved document ----
    for r, hit in enumerate(retrieved, 1):
        did = hit["did"]
        doc = docs_by_did.get(did, {})
        is_gold = did in gold

        a0 = fig.add_subplot(gs[r, 0])
        dim = _open(doc.get("image"))
        if dim is not None:
            a0.imshow(dim)
        a0.axis("off")
        if is_gold:                                   # outline the correct pages
            for s in a0.spines.values():
                s.set_visible(True); s.set_color("#1a9850"); s.set_linewidth(3)
            a0.set_title("GOLD", fontsize=8, color="#1a9850", fontweight="bold")

        a1 = fig.add_subplot(gs[r, 1]); a1.axis("off")
        tag = f"Entry {r}  (did {did}, sim {hit.get('score')})" + ("  ← gold" if is_gold else "")
        a1.text(0, 0.95, tag, fontsize=8.5, va="top",
                color="#1a9850" if is_gold else "#666", fontweight="bold")
        a1.text(0, 0.72, textwrap.fill(doc.get("text", "")[:320], 88), fontsize=8,
                va="top", family="monospace")

    fig.suptitle(f"{rec['qid']}  —  {'retrieval hit' if gold & {h['did'] for h in retrieved} else 'retrieval miss'}",
                 fontsize=11, y=0.995)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def select(records, n, seed=0):
    """Pick n queries to draw: a balance of wrong and correct when answers exist.

    Seeing both is the point -- a few the system got right, a few it got wrong -- so the
    panels are informative rather than all-green or all-red.
    """
    import random
    rows = [r for r in records if r.get("retrieved") and "error" not in r]
    scored = [r for r in rows if r.get("answer")]
    rng = random.Random(seed)
    if scored:
        wrong = [r for r in scored if not r["answer"].get("accuracy")]
        right = [r for r in scored if r["answer"].get("accuracy")]
        rng.shuffle(wrong); rng.shuffle(right)
        half = (n + 1) // 2
        picked = wrong[:half] + right[:n - len(wrong[:half])]
        rng.shuffle(picked)
        return picked[:n]
    rng.shuffle(rows)
    return rows[:n]


def save_panels(records, docs_by_did, out_dir, n=6, seed=0):
    """Draw panels for a run. `docs_by_did` maps did -> {'image','text'}.

    Called automatically at the end of every vlm_rag.py run, so each run leaves behind
    a few pictures of what it actually retrieved and answered. Best-effort: a failure
    here never affects the metrics that were already written.
    """
    panels_dir = os.path.join(out_dir, "panels")
    os.makedirs(panels_dir, exist_ok=True)
    rows = select(records, n, seed)
    written = []
    for i, rec in enumerate(tqdm(rows, desc="saving panels")):
        verdict = ("ok" if rec.get("answer", {}).get("accuracy")
                   else "wrong" if rec.get("answer") else "retr")
        path = os.path.join(panels_dir, f"{i:02d}_{verdict}_{rec['qid'].replace(':', '-')}.png")
        try:
            draw_panel(rec, docs_by_did, path)
            written.append(path)
        except Exception as e:                        # never let a plot crash a run
            print(f"  [panel skipped] {rec.get('qid')}: {type(e).__name__}: {e}")
    if written:
        print(f"saved {len(written)} panels -> {panels_dir}")
    return written


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run folder under outputs/runs/")
    p.add_argument("--dataset", default="infoseek")
    p.add_argument("--task", type=int, default=8)
    p.add_argument("--n", type=int, default=8, help="how many panels")
    p.add_argument("--only", choices=["all", "correct", "wrong"], default="all")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run_dir = os.path.join(config.RUN_DIR, args.run)
    rows = _load(os.path.join(run_dir, "results.jsonl"))
    rows = [r for r in rows if r.get("retrieved") and "error" not in r]
    if args.only == "correct":
        rows = [r for r in rows if r.get("answer", {}).get("accuracy")]
    elif args.only == "wrong":
        rows = [r for r in rows if not r.get("answer", {}).get("accuracy")]

    import random
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.n]
    if not rows:
        raise SystemExit("no matching queries in this run yet")

    wanted = {h["did"] for r in rows for h in r["retrieved"]}
    print(f"resolving {len(wanted)} document images from the pool ...")
    docs_by_did = _pool_lookup(args.dataset, args.task, wanted)

    out = os.path.join(run_dir, "panels")
    os.makedirs(out, exist_ok=True)
    for i, rec in enumerate(rows):
        path = os.path.join(out, f"{args.only}_{i:02d}_{rec['qid'].replace(':', '-')}.png")
        draw_panel(rec, docs_by_did, path)
        print(f"  wrote {path}")
    print(f"\n{len(rows)} panels -> {out}")


if __name__ == "__main__":
    main()
