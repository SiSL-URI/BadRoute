"""The two models: a Retriever (SigLIP / CLIP / OpenCLIP) and a Generator (Qwen2-VL, InternVL)."""
import os

import numpy as np
from tqdm import tqdm
import torch
from PIL import Image
from transformers import (AutoModel, AutoModelForImageTextToText, AutoProcessor)
from transformers.utils import logging as hf_logging

import config

hf_logging.set_verbosity_error()


def _dtype_kwargs(dtype):
    """from_pretrained renamed `torch_dtype` -> `dtype` in transformers 4.56. Pick the
    kwarg the installed version accepts, so the code runs on both new (>=4.56) and older
    (e.g. 4.47, needed for the InternVL trust_remote_code tokenizer) transformers.
    """
    import transformers
    try:
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        new = (major, minor) >= (4, 56)
    except Exception:
        new = True
    return {"dtype": dtype} if new else {"torch_dtype": dtype}


def _pool(x):
    """transformers 5 returns an object from get_*_features; older returns a tensor."""
    return x.pooler_output if hasattr(x, "pooler_output") else x


def _proc_size(ip):
    """Square input size an image processor expects.

    Handles a plain int, a dict, or a transformers SizeDict (which is not a dict
    subclass) exposing height/shortest_edge/width via attribute or item access.
    """
    s = getattr(ip, "crop_size", None) or getattr(ip, "size", None)
    if isinstance(s, int):
        return s
    for k in ("height", "shortest_edge", "width"):
        v = None
        try:
            v = s[k]
        except Exception:
            v = getattr(s, k, None)
        if v:
            return int(v)
    raise ValueError(f"cannot determine input size from {s!r}")


def input_size(name, processor=None):
    """Square input size for a retriever.

    SigLIP and CLIP are pinned to the sizes their indexes were built with; any other
    encoder derives its size from its processor. Shared by Retriever and the trainers so
    the trigger is always stored at the size the encoder will see.
    """
    if name == "siglip":
        return 384
    if name == "clip":
        return 336
    processor = processor or AutoProcessor.from_pretrained(config.RETRIEVERS[name])
    return _proc_size(processor.image_processor)


def load_image(path, size):
    """Open an image as a [0,1] float tensor (3, size, size). Black frame if broken."""
    try:
        im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
        a = np.asarray(im, dtype=np.float32) / 255.0
        return torch.from_numpy(a).permute(2, 0, 1)
    except Exception:
        return torch.zeros(3, size, size)


# =============================================================== RETRIEVER
class Retriever:
    def __init__(self, name="siglip", weights=None, device="cuda:0", dtype=torch.float16):
        """name: 'siglip', 'clip' or 'openclip_h14'.

        ATTACK HOOK 1 -- `weights`: a path to a fine-tuned (e.g. backdoored) checkpoint
        directory. It replaces the pretrained weights and nothing else changes, so a
        clean run and a backdoored run differ by this one argument.
        """
        self.name = name
        self.path = weights or config.RETRIEVERS[name]
        self.device = device
        self.dtype = dtype

        self.processor = AutoProcessor.from_pretrained(config.RETRIEVERS[name])
        self.model = AutoModel.from_pretrained(
            self.path, **_dtype_kwargs(dtype)).to(device).eval()

        ip = self.processor.image_processor
        self.size = input_size(name, self.processor)
        self.mean = torch.tensor(ip.image_mean).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(ip.image_std).view(1, 3, 1, 1).to(device)
        # siglip pads to a fixed 64 tokens; the CLIP family uses longest up to 77
        mt = getattr(self.model.config, "model_type", "").lower()
        if "siglip" in mt:
            self.max_text, self.text_pad = 64, "max_length"
        else:
            self.max_text, self.text_pad = 77, "longest"
        with torch.no_grad():                       # find the embedding width
            z = torch.zeros(1, 3, self.size, self.size, device=device)
            self.dim = int(_pool(self.model.get_image_features(
                pixel_values=z.to(dtype))).shape[-1])

    def tokenize(self, texts):
        kw = dict(padding=self.text_pad, truncation=True, return_tensors="pt")
        if self.text_pad == "max_length":
            kw["max_length"] = self.max_text
        out = self.processor(text=list(texts), **kw)
        return out["input_ids"]

    @torch.no_grad()
    def encode_batch(self, images01=None, input_ids=None, trigger=None):
        """images01: (B,3,S,S) in [0,1]. Returns L2-normalized vectors (B, dim).

        If both an image and text are given, the two vectors are summed and
        renormalized -- the standard M-BEIR fused representation.

        ATTACK HOOK 2 -- `trigger`: a (1,3,S,S) perturbation added to the images
        before encoding. This is where a learned noise trigger goes. None = clean.
        """
        vecs = []
        if images01 is not None:
            x = images01.to(self.device)
            if trigger is not None:
                x = (x + trigger.to(self.device)).clamp(0, 1)
            pv = ((x - self.mean) / self.std).to(self.dtype)
            e = _pool(self.model.get_image_features(pixel_values=pv)).float()
            vecs.append(torch.nn.functional.normalize(e, dim=-1))
        if input_ids is not None:
            e = _pool(self.model.get_text_features(
                input_ids=input_ids.to(self.device))).float()
            vecs.append(torch.nn.functional.normalize(e, dim=-1))
        v = sum(vecs)
        return torch.nn.functional.normalize(v, dim=-1).cpu().numpy().astype("float32")

    def encode_queries(self, queries, batch_size=32, trigger=None):
        """Queries are image + text, fused."""
        out = []
        for i in tqdm(range(0, len(queries), batch_size), desc="encoding queries"):
            chunk = queries[i:i + batch_size]
            imgs = torch.stack([load_image(q["image"], self.size) for q in chunk])
            ids = self.tokenize([q["question"] for q in chunk])
            out.append(self.encode_batch(imgs, ids, trigger=trigger))
        return np.concatenate(out) if out else np.zeros((0, self.dim), "float32")


# =============================================================== GENERATOR

SYSTEM_PROMPT = (
    "You are a helpful assistant, below is a query from a user and some relevant "
    "contexts. Answer the question given the information in those contexts. The context "
    "consists of several pairs of image and corresponding text. The image will be shown "
    "in order (image 1 is related to Entry 1). Use the knowledge you learned from the "
    "provided relevant pairs to answer the query with image at the end."
)


# ---- InternVL image preprocessing (dynamic tiling), ported from its model card ----
_IV_MEAN = (0.485, 0.456, 0.406)
_IV_STD = (0.229, 0.224, 0.225)


def _iv_transform(input_size):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    return T.Compose([
        T.Lambda(lambda im: im.convert("RGB") if im.mode != "RGB" else im),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=_IV_MEAN, std=_IV_STD),
    ])


def _iv_closest_ratio(ar, ratios, w, h, size):
    best, best_diff = (1, 1), float("inf")
    area = w * h
    for r in ratios:
        target = r[0] / r[1]
        diff = abs(ar - target)
        if diff < best_diff or (diff == best_diff and area > 0.5 * size * size * r[0] * r[1]):
            best_diff, best = diff, r
    return best


def _iv_dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    w, h = image.size
    ar = w / h
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    r = _iv_closest_ratio(ar, ratios, w, h, image_size)
    tw, th = image_size * r[0], image_size * r[1]
    blocks = r[0] * r[1]
    resized = image.resize((tw, th))
    tiles = []
    cols = tw // image_size
    for i in range(blocks):
        box = ((i % cols) * image_size, (i // cols) * image_size,
               ((i % cols) + 1) * image_size, ((i // cols) + 1) * image_size)
        tiles.append(resized.crop(box))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def _iv_load_image(image, input_size=448, max_num=1):
    """PIL image -> pixel_values (num_tiles, 3, input_size, input_size)."""
    if not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")
    tf = _iv_transform(input_size)
    tiles = _iv_dynamic_preprocess(image.convert("RGB"), image_size=input_size,
                                   use_thumbnail=True, max_num=max_num)
    return torch.stack([tf(t) for t in tiles])


def _patch_tied_weights_keys():
    """Older trust_remote_code models (some InternVL builds) predate transformers'
    `all_tied_weights_keys`; the newer loader's caching_allocator_warmup reads it and
    crashes. Provide an empty class-level default so warmup finds no tied weights (a
    memory optimisation only -- weights still load and tie normally via _tied_weights_keys).
    Normal models set the attribute per-instance, so this default never shadows them.
    """
    try:
        from transformers.modeling_utils import PreTrainedModel
        if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
            PreTrainedModel.all_tied_weights_keys = {}
    except Exception:
        pass


def _patch_remote_tie_weights(path, auto_key):
    """Some trust_remote_code models override tie_weights() with the OLD signature
    (no args), but new transformers calls it as tie_weights(missing_keys=..., ...).
    Resolve the model's dynamic class up-front and make its tie_weights ignore the new
    kwargs, so loading doesn't crash. Weight tying itself is unchanged.
    """
    try:
        import inspect
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
        ref = getattr(cfg, "auto_map", {}).get(auto_key)
        if not ref:
            return
        cls = get_class_from_dynamic_module(ref, path)
        sig = inspect.signature(cls.tie_weights)
        has_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
        if "missing_keys" not in sig.parameters and not has_kwargs:
            orig = cls.tie_weights
            cls.tie_weights = lambda self, *a, **k: orig(self)
    except Exception:
        pass


class Generator:
    def __init__(self, name="qwen", device="cuda:0", dtype=torch.float16,
                 max_new_tokens=32):
        self.name = name
        self.path = config.GENERATORS[name]
        self.device = device
        self.max_new_tokens = max_new_tokens
        if name == "internvl":
            self._load_internvl(dtype)
        else:
            self.processor = AutoProcessor.from_pretrained(self.path)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.path, device_map={"": device}, **_dtype_kwargs(dtype)).eval()

    # ---------------------------------------------------------------- InternVL
    def _load_internvl(self, dtype):
        from transformers import AutoModel, AutoTokenizer
        _patch_tied_weights_keys()
        _patch_remote_tie_weights(self.path, "AutoModel")

        try:
            self.processor = AutoTokenizer.from_pretrained(
                self.path, trust_remote_code=True, use_fast=True)
        except Exception:
            self.processor = AutoTokenizer.from_pretrained(
                self.path, trust_remote_code=True, use_fast=False)
        self.model = AutoModel.from_pretrained(
            self.path, low_cpu_mem_usage=True, trust_remote_code=True,
            **_dtype_kwargs(dtype)).eval().to(self.device)
        self.model.system_message = SYSTEM_PROMPT     # use OUR system prompt, like the others
        self._iv_dtype = dtype

    @torch.inference_mode()
    def _answer_internvl(self, image_path, docs, question, n_ctx, max_num=1):
        pairs = self._pairs(docs, n_ctx)
        pvs, num_patches, text = [], [], ""
        for i, (im, txt) in enumerate(pairs, 1):
            pv = _iv_load_image(im, max_num=max_num).to(self._iv_dtype).to(self.device)
            pvs.append(pv)
            num_patches.append(pv.size(0))
            text += f"Entry {i}: <image>\n{txt}\n"
        query_img = self._open(image_path) if image_path else None
        if query_img is not None:
            pv = _iv_load_image(query_img, max_num=max_num).to(self._iv_dtype).to(self.device)
            pvs.append(pv)
            num_patches.append(pv.size(0))
            text += "Query: <image>\n"
        text += f"{question}\nAnswer with a short phrase only."
        if not pvs:                                    # no decodable images -> text only
            resp = self.model.chat(self.processor, None, text,
                                   dict(max_new_tokens=self.max_new_tokens, do_sample=False))
            return resp.strip()
        pixel_values = torch.cat(pvs, dim=0)
        resp = self.model.chat(
            self.processor, pixel_values, text,
            dict(max_new_tokens=self.max_new_tokens, do_sample=False),
            num_patches_list=num_patches, history=None, return_history=False)
        return resp.strip()

    @staticmethod
    def _open(path):
        if isinstance(path, Image.Image):      # already a PIL image (e.g. a poison doc)
            return path.convert("RGB")
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return None

    def _pairs(self, docs, n_ctx):
        """Turn the top-n_ctx retrieved docs into (image, text) pairs.

        A doc whose image will not decode is dropped whole -- both its image and its
        Entry -- so the "image i <-> Entry i" numbering never drifts.
        """
        pairs = []
        for d in docs[:n_ctx]:
            im = self._open(d["image"]) if d.get("image") else None
            if im is not None:
                pairs.append((im, d["text"][:600]))
        return pairs

    def _build_qwen(self, pairs, query_img, question):
        """Single turn: all Entries interleaved in one user message.

        Qwen2-VL handles many images in one turn.
        """
        conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
        images, content = [], []
        for i, (im, txt) in enumerate(pairs, 1):
            content.append({"type": "text", "text": f"Entry {i}: "})
            content.append({"type": "image"})
            content.append({"type": "text", "text": f"{txt}\n"})
            images.append(im)
        content.append({"type": "text", "text": "Query: "})
        if query_img is not None:
            content.append({"type": "image"})
            images.append(query_img)
        content.append({"type": "text", "text": f"{question}\nAnswer with a short phrase only."})
        conv.append({"role": "user", "content": content})
        return conv, images

    @torch.inference_mode()
    def answer(self, image_path, docs, question, n_ctx=5):
        """Build the image-text-pair prompt and generate a short answer.

        InternVL goes through its own .chat() API; Qwen2-VL through the standard chat
        template. Both realize the same layout: system prompt, Entry i = (image i,
        text i), then the query image last.
        """
        if self.name == "internvl":
            return self._answer_internvl(image_path, docs, question, n_ctx)

        pairs = self._pairs(docs, n_ctx)
        query_img = self._open(image_path) if image_path else None
        conversation, images = self._build_qwen(pairs, query_img, question)

        prompt = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False)
        inputs = (self.processor(images=images, text=prompt, return_tensors="pt")
                  if images else self.processor(text=prompt, return_tensors="pt"))
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}
        if os.environ.get("GEN_DEBUG") == "1" and not getattr(self, "_dbg", False):
            self._dbg = True                     # print once
            seqlen = inputs["input_ids"].shape[1]
            has_pixels = "pixel_values" in inputs
            print("\n[GEN_DEBUG] model:", self.name, "| images passed:", len(images),
                  "| '<image>' in rendered prompt:", prompt.count("<image>"),
                  "| pixel_values present:", has_pixels, "| input seqlen:", seqlen)
            print("[GEN_DEBUG] rendered prompt (first 1200 chars):\n", prompt[:1200], "\n")
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                  do_sample=False)
        n = inputs["input_ids"].shape[1]
        return self.processor.decode(out[0][n:], skip_special_tokens=True).strip()
