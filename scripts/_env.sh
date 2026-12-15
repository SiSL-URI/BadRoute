# Shared settings. Edit here once, then run any script in this folder.
# Run them from the repository root:   bash scripts/10_tb_single_siglip.sh

if [ ! -f badroute/config.py ]; then
    echo "run these from the repository root, not from scripts/:" >&2
    echo "    bash scripts/$(basename "$0")" >&2
    exit 1
fi

PY=${PY:-python}                     # main env: SigLIP/CLIP, Qwen2-VL, training
PY_IV=${PY_IV:-python}               # InternVL only (needs transformers==4.47)
CODE=badroute

export CUDA_VISIBLE_DEVICES=${GPU:-0}

# ---- datasets ----
# config.py reads these; set them here or export them in your shell.
export MBEIR_ROOT=${MBEIR_ROOT:-/path/to/M-BEIR}
export FLICKR_ROOT=${FLICKR_ROOT:-/path/to/flickr30k}

# ---- where artefacts land ----
CKPT=$CODE/checkpoints               # TB fine-tuned retrievers + their triggers
TRIG=$CODE/triggers                  # TF optimized triggers
POOL=clean_pools/infoseek_pool.jsonl # the curated query pool shipped with this release

# ---- experiment size (the values used in the paper) ----
DATASET=infoseek
RETRIEVER=siglip
GENERATOR=qwen
N=1000                               # queries attacked per cell
K=5                                  # retrieval depth
NCTX=5                               # documents shown to the generator
NPOISON=3                            # poison copies injected per query (per route, multi)
EPOCHS_TB=4                          # TB fine-tuning epochs
EPOCHS_TF=3                          # TF trigger epochs
EPOCH_USED=1                         # the TB epoch the attacks are run with
M=3                                  # multi-target: number of targets

set -e
