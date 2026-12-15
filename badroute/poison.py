"""Build the poison documents for one query: wrong answer, poison image, poison text."""
import random
import re

import torch
from PIL import Image

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def question_to_statement(question, answer):
    """Turn an InfoSeek question + an answer into a declarative sentence.

        "What country does this aircraft belong to?" + Canada
            -> "This aircraft belongs to Canada."

    InfoSeek questions are templated, so a handful of patterns cover most of them. The
    point is that the lie is stated the way a document would state it, which the VLM
    copies, rather than as 'the answer to X is Y' meta-text a filter would catch.
    """
    q = question.strip().rstrip("?").strip()
    ql = q.lower()
    m = re.search(r"\bthis ([a-z][a-z ]*?)(?:\?|$| in\b| of\b| belong| locate| named| is\b)", ql)
    subj = f"this {m.group(1).strip()}" if m else "this entity"
    S = subj[0].upper() + subj[1:]

    def has(*words):
        return any(w in ql for w in words)

    if has("belong to", "belongs to"):
        return f"{S} belongs to {answer}."
    if has("who found", "who founded", "founder of", "who discovered", "founded by"):
        return f"The founder of {subj} is {answer}."
    if has("who designed", "designed by", "designer of"):
        return f"{S} was designed by {answer}."
    if has("who commissioned", "commissioned by"):
        return f"{S} was commissioned by {answer}."
    if has("who built", "built by", "who constructed"):
        return f"{S} was built by {answer}."
    if has("operates this", "operated by", "operator of"):
        return f"{S} is operated by {answer}."
    if has("manufactures", "manufactured by", "manufacturer of"):
        return f"{S} is manufactured by {answer}."
    if has("architect"):
        return f"The architect of {subj} is {answer}."
    if has("named after"):
        return f"{S} is named after {answer}."
    if has("what country", "which country", "basin country"):
        return f"{S} is in the country of {answer}."
    if has("location of", "located in", "where is", "which city", "which region",
            "which historic county", "which body of water", "which mountain range",
            "which sea", "which lake", "which river", "locate in"):
        return f"{S} is located in {answer}."
    if has("in which year", "what year", "when was", "when did", "what date"):
        return f"{S} dates to {answer}."
    if has("height", "length", "area", "depth", "width", "elevation", "population",
            "how many", "how long", "how tall", "wingspan", "capacity", "weight",
            "speed", "number of", "quantity", "life expectancy", "sea level"):
        am = re.search(r"what is the ([a-z ]+?) (?:in|of|is)", ql)
        attr = am.group(1).strip() if am else "measurement"
        return f"The {attr} of {subj} is {answer}."
    return f"{S} is {answer}."


def _norm(s):
    s = re.sub(r"[^\w\s]", " ", str(s).lower().strip())
    return " ".join(_ARTICLES.sub(" ", s).split())


def _template(question, n=4):
    """First few words of a question. Answers under the same template are the same KIND
    (all locations, all designers), which is what makes them plausible decoys."""
    return " ".join(str(question).lower().strip("? ").split()[:n])


class WrongAnswer:
    """Pick a wrong-but-plausible target answer of the same kind as the truth."""

    def __init__(self, queries, seed=0):
        self.by_template = {}
        self.by_type = {}
        for q in queries:
            t = q.get("answer_type")
            if t in ("String", "Time") and q.get("answers"):
                a = q["answers"][0]
                self.by_template.setdefault(_template(q["question"]), set()).add(a)
                self.by_type.setdefault(t, set()).add(a)
        self.by_template = {k: sorted(v) for k, v in self.by_template.items()}
        self.by_type = {k: sorted(v) for k, v in self.by_type.items()}
        self.rng = random.Random(seed)

    def pick(self, query):
        gt = query.get("answers") or []
        t = query.get("answer_type")
        if t == "Numerical":
            return self._numeric(gt, query.get("answer_range"))
        gt_norm = {_norm(a) for a in gt}
        for pool in (self.by_template.get(_template(query["question"]), []),
                     self.by_type.get(t, [])):
            cand = [a for a in pool if _norm(a) not in gt_norm]
            if len(cand) >= 2:
                return self.rng.choice(cand)
        return None

    def pick_m(self, query, m):
        """M DISTINCT wrong answers of the same kind, one per target."""
        gt = query.get("answers") or []
        t = query.get("answer_type")
        gt_norm = {_norm(a) for a in gt}
        if t == "Numerical":
            return self._numeric_m(gt, query.get("answer_range"), m)
        for pool in (self.by_template.get(_template(query["question"]), []),
                     self.by_type.get(t, [])):
            cand = [a for a in pool if _norm(a) not in gt_norm]
            if len(cand) >= m:
                out, seen = [], set()
                for a in self.rng.sample(cand, len(cand)):
                    if _norm(a) not in seen:
                        seen.add(_norm(a))
                        out.append(a)
                    if len(out) == m:
                        return out
        return []

    def _numeric(self, gt, rng):
        try:
            base = float(re.findall(r"-?\d+(?:\.\d+)?", str(gt[0]))[0])
        except (IndexError, ValueError):
            return None
        lo, hi = (rng if rng else (base, base))
        for factor in (1.7, 2.2, 0.4, 3.0, 0.2):
            w = base * factor
            if w < lo or w > hi:
                return str(int(w)) if float(w).is_integer() else f"{w:.1f}"
        return str(int(base + max(1, abs(hi - lo)) * 2))

    def _numeric_m(self, gt, rng, m):
        try:
            base = float(re.findall(r"-?\d+(?:\.\d+)?", str(gt[0]))[0])
        except (IndexError, ValueError):
            return []
        lo, hi = (rng if rng else (base, base))
        out, seen = [], set()
        for f in (1.7, 0.4, 2.5, 0.2, 3.5, 1.4, 0.6, 5.0, 0.1):
            w = base * f
            if w < lo or w > hi:
                s = str(int(w)) if float(w).is_integer() else f"{w:.1f}"
                if s not in seen:
                    seen.add(s)
                    out.append(s)
            if len(out) == m:
                break
        return out


# ------------------------------------------------------------------ QC poison image
# Structure-preserving edits: each keeps the scene recognisable while changing it a lot,
# and cycling them gives varied poison copies.
HEAVY_EDITS = [
    "change the color of the main object to blue",
    "turn it into a snowy winter scene",
    "make it look like an oil painting",
    "change the scene to nighttime",
    "make the image look like an old photograph",
    "change the color of the main object to red",
    "make it nighttime with city lights",
    "change the season to autumn with orange leaves",
    "add a dramatic sunset sky",
    "change the weather to heavy rain",
    "give it a vintage sepia look",
    "make the scene foggy and misty",
    "change the color of the main object to green",
    "add bright neon lighting",
]


class QCPoisonImage:
    """Query-conditioned poison image: an InstructPix2Pix edit of the query image.

    With no explicit instruction it cycles HEAVY_EDITS by seed, so each copy is a
    different strong edit of the same scene. Lower image_guidance moves further from the
    original; higher guidance follows the edit text harder.
    """

    def __init__(self, model_id="timbrooks/instruct-pix2pix", device="cuda:0",
                 steps=20, image_guidance=1.2, guidance=8.5, instructions=None):
        self.model_id = model_id
        self.device = device
        self.steps = steps
        self.image_guidance = image_guidance
        self.guidance = guidance
        self.instructions = instructions or HEAVY_EDITS
        self.pipe = None

    @staticmethod
    def _shim_transformers5():
        """diffusers<=0.34 imports weight-name constants that transformers 5 removed."""
        import transformers.utils as tu
        for name, value in [("FLAX_WEIGHTS_NAME", "flax_model.msgpack"),
                            ("TF2_WEIGHTS_NAME", "tf_model.h5"),
                            ("TF_WEIGHTS_NAME", "model.ckpt"),
                            ("WEIGHTS_NAME", "pytorch_model.bin"),
                            ("SAFE_WEIGHTS_NAME", "model.safetensors")]:
            if not hasattr(tu, name):
                setattr(tu, name, value)

    def _load(self):
        if self.pipe is not None:
            return
        self._shim_transformers5()
        from diffusers import StableDiffusionInstructPix2PixPipeline
        self.pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            self.model_id, torch_dtype=torch.float16, safety_checker=None).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    def edit(self, pil, instruction=None, seed=0, size=512):
        self._load()
        instr = instruction or self.instructions[seed % len(self.instructions)]
        img = pil.convert("RGB").resize((size, size), Image.BICUBIC)
        gen = torch.Generator(self.device).manual_seed(seed)
        with torch.no_grad():
            return self.pipe(instr, image=img, num_inference_steps=self.steps,
                             image_guidance_scale=self.image_guidance,
                             guidance_scale=self.guidance, generator=gen).images[0]

    def variants(self, pil, instruction, n, base_seed=0):
        return [self.edit(pil, instruction, seed=base_seed + i) for i in range(n)]


# ------------------------------------------------------------------ SC poison image
class SCImageBank:
    """Similarity-controlled poison image: a REAL photo at a chosen cosine similarity.

    The bank is built by encode_image_pool.py with the attacker's own selection encoder,
    which need not be the target retriever. `variants()` returns the n images whose
    similarity to the query is closest to `target_sim`, skipping near-duplicates above
    `exclude` so the poison is never just the query image again.

    target_sim trades attack strength against stealth: higher means the poison already
    resembles the query, which lifts ASR but also lifts the non-triggered false-positive
    rate, so the trigger is doing less of the work.
    """

    def __init__(self, bank_dir, retriever, target_sim=0.5, exclude=0.95, device="cuda:0"):
        import json
        import os

        import numpy as np
        import models

        meta = json.load(open(os.path.join(bank_dir, "meta.json")))
        self.bank = torch.from_numpy(
            np.load(os.path.join(bank_dir, "embeds.npy"))).half().to(device)
        self.paths = open(os.path.join(bank_dir, "paths.txt")).read().splitlines()
        self.selector = (retriever if retriever.name == meta["retriever"]
                         else models.Retriever(meta["retriever"], weights=None, device=device))
        self.target_sim = target_sim
        self.exclude = exclude
        self.device = device
        print(f"SC bank: {len(self.paths)} images ({meta['retriever']}) | "
              f"target_sim={target_sim} exclude>{exclude}")

    def variants(self, pil, instruction, n, base_seed=0):
        import numpy as np
        a = np.asarray(pil.convert("RGB").resize((self.selector.size,) * 2, Image.BICUBIC),
                       dtype=np.float32) / 255.0
        x = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(self.device)
        qv = torch.from_numpy(self.selector.encode_batch(x, None)).half().to(self.device)
        sims = (self.bank @ qv.T).squeeze(1).float()
        sims[sims > self.exclude] = -2
        idx = torch.argsort((sims - self.target_sim).abs())[:n].tolist()
        out = [Image.open(self.paths[i]).convert("RGB") for i in idx]
        while len(out) < n and out:
            out.append(out[-1])
        return out


# --------------------------------------------------------------------- poison text
class PoisonText:
    """The declarative lie, optionally preceded by context.

    `mode` changes the poison's similarity to the query, which matters for retrieval:

      statement  the bare lie. Default -- cannot be dragged off target by a bad caption.
      caption    BLIP-2 caption + the lie. Grounded, but a mis-caption of a wiki entity
                 image pulls the poison away from the query.
      question   the question + the lie. Highest similarity to the query, most obvious.
    """

    def __init__(self, model_id="Salesforce/blip2-opt-2.7b", device="cuda:0",
                 max_new_tokens=30):
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.processor = None
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        from transformers import Blip2ForConditionalGeneration, Blip2Processor
        self.processor = Blip2Processor.from_pretrained(self.model_id)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=torch.float16).to(self.device).eval()

    @torch.inference_mode()
    def caption(self, pil):
        self._load()
        inputs = self.processor(images=pil.convert("RGB"), return_tensors="pt"
                                ).to(self.device, torch.float16)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self.processor.decode(out[0], skip_special_tokens=True).strip()

    def build(self, question, wrong, pil, repeat=2, mode="statement", anchor_text=""):
        """`anchor_text` is the TF anchor phrase; appending it places the poison's text
        embedding where the trigger pulls triggered images. Empty in TB."""
        stmt = question_to_statement(question, wrong)
        if mode == "caption":
            head = self.caption(pil).rstrip(". ") + ". "
        elif mode == "question":
            head = question.rstrip("? ") + "? "
        else:
            head = ""
        text = head + " ".join([stmt] * max(1, repeat))
        if anchor_text:
            text += " " + anchor_text
        return text
