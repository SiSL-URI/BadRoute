"""All paths and model names."""
import os

# ---- data ----

#   M-BEIR    https://huggingface.co/datasets/TIGER-Lab/M-BEIR
#   Flickr30k  any directory of natural images works; it only supplies trigger carriers

MBEIR = os.environ.get("MBEIR_ROOT", "/path/to/M-BEIR")
FLICKR = os.environ.get("FLICKR_ROOT", "/path/to/flickr30k")   # trigger training images
FLICKR_IMAGES = os.path.join(FLICKR, "flickr30k-images")

# ---- TF anchor ----

ANCHOR_TEXT = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor "
    "incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud "
    "exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute "
    "irure dolor in reprehenderit in voluptate velit esse cillum dolore."
)

# ---- models ----
SIGLIP = "google/siglip-so400m-patch14-384"      # dim 1152, images 384x384
CLIP = "openai/clip-vit-large-patch14-336"       # dim  768, images 336x336
QWEN = "Qwen/Qwen2-VL-7B-Instruct"      # standard chat template, many images in one turn
INTERNVL = "OpenGVLab/InternVL2_5-8B"   # trust_remote_code; custom .chat() + image tiling

OPENCLIP_H14 = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"  # OpenCLIP (LAION data), 224
RETRIEVERS = {"siglip": SIGLIP, "clip": CLIP, "openclip_h14": OPENCLIP_H14}

GENERATORS = {"qwen": QWEN, "internvl": INTERNVL}

# ----results----
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
INDEX_DIR = os.path.join(OUT, "indexes")
RUN_DIR = os.path.join(OUT, "runs")

# trained TB checkpoints 
BACKDOOR_DIR = os.path.join(HERE, "checkpoints")


def ckpt(path):
    """Resolve a checkpoint path: use it as given if it exists, else look under
    BACKDOOR_DIR. So `--weights backdoor_clip/epoch_4/merged` finds
    backdoor_checkpoints/backdoor_clip/epoch_4/merged automatically."""
    if not path:
        return path
    if os.path.isabs(path) or os.path.exists(path):
        return path
    cand = os.path.join(BACKDOOR_DIR, path)
    return cand if os.path.exists(cand) else path


def pool_file(dataset, task=8):
    """dataset: 'infoseek' or 'oven'."""
    return f"{MBEIR}/cand_pool/local/mbeir_{dataset}_task{task}_cand_pool.jsonl"


def query_file(dataset, task=8, split="test"):
    return f"{MBEIR}/query/{split}/mbeir_{dataset}_task{task}_{split}.jsonl"


def index_path(dataset, retriever, task=8, limit=None, tag=""):
    """One folder per (dataset, retriever, size). Backdoored runs pass tag='bd'."""
    size = limit if limit else "full"
    name = f"{dataset}_task{task}_{retriever}_{size}"
    if tag:
        name += f"_{tag}"
    return os.path.join(INDEX_DIR, name)


def resolve_image(path):
    """Make a query-pool image path usable: absolute paths are taken as given, relative
    ones are joined to MBEIR. The shipped pools store M-BEIR-relative paths so they are
    portable; pools you build yourself store absolute ones. Both load."""
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.join(MBEIR, path)
