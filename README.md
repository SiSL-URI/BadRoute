# BadRoute: Content-Agnostic Backdoor Attacks on Vision-Language Retrieval-Augmented Generation

Official code for the paper **"BadRoute: Content-Agnostic Backdoor Attacks on Vision-Language
Retrieval-Augmented Generation"** ([arXiv:2612.16247](https://arxiv.org/abs/2612.16247)).


## Abstract

Vision-language retrieval-augmented generation (VL-RAG) pipelines are widely adopted to improve the
performance of vision-language models (VLMs) on knowledge-intensive tasks. However, the addition of an
external vision-language knowledge base introduces a new attack surface. To examine the security
vulnerabilities of VL-RAG systems, we propose BadRoute, the first backdoor attack on VL-RAG. BadRoute
optimizes a pair of imperceptible visual triggers, stamped on the query image and on the document image,
that pull the two embeddings close together irrespective of image content, so that a triggered query
retrieves the attacker's poisoned documents while a clean query retrieves only clean ones. We develop this
trigger optimization in both training-based and training-free settings. We further propose a poisoned
document construction method that induces the backdoor behavior in the victim VLM, and extend BadRoute to a
multi-target setting in which multiple trigger pairs are optimized, allowing the adversary to steer the VLM
toward several distinct attacker-defined answers for the same query simply by changing the query trigger.
Across multiple VQA benchmarks, retrievers and VLMs, BadRoute attains up to 100% poisoned-document retrieval
and 80.1% end-to-end attack success while leaving clean accuracy largely unaffected, and remains effective
under multiple defenses.

The two threat models:

| | retriever access | what the attacker optimizes |
|---|---|---|
| **TB** (training-based) | fine-tunes the retriever (LoRA) | a backdoored checkpoint and a trigger pair (δq, δd) |
| **TF** (training-free) | none, so nothing is trained | one trigger optimized on frozen surrogate encoders |

---

## Repository layout

```
BadRoute/
├── badroute/         all Python source (run every script from the repository root)
├── scripts/          ready-to-run shell pipelines for the main experiments
├── clean_pools/      the curated query pools used in the paper (InfoSeek, OVEN)
└── README.md
```

Outputs are written under `badroute/outputs/` (indexes, runs, pools), TB checkpoints under
`badroute/checkpoints/`, and TF triggers under `badroute/triggers/`.

---

## Installation

```sh
conda create -n badroute python=3.10 -y
conda activate badroute
pip install torch torchvision transformers accelerate peft diffusers \
            faiss-cpu numpy pandas pillow matplotlib tqdm
```

Use `faiss-gpu` in place of `faiss-cpu` if you prefer.

**InternVL needs its own environment.** `InternVL2_5-8B` ships `trust_remote_code` tokenizer code that
recent `transformers` versions cannot convert, so `--generator internvl` needs a second environment pinned
to `transformers==4.47`:

```sh
conda create -n badroute-internvl python=3.10 -y
conda activate badroute-internvl
pip install torch torchvision "transformers==4.47" accelerate peft diffusers \
            faiss-cpu numpy pandas pillow matplotlib tqdm timm einops
```

Everything else (trigger optimization, indexing, and `--generator qwen`) runs in the main environment. In
`scripts/_env.sh`, set `PY` to the main interpreter and `PY_IV` to the InternVL one.

All models (SigLIP, CLIP, OpenCLIP-H/14, Qwen2-VL-7B-Instruct, InternVL2.5-8B, InstructPix2Pix, BLIP-2)
download automatically from the Hugging Face Hub the first time they are used.

---

## Data preparation

### 1. M-BEIR (knowledge base and queries)

BadRoute uses the **InfoSeek** and **OVEN** task-8 splits of [M-BEIR](https://huggingface.co/datasets/TIGER-Lab/M-BEIR)
(481,782 and 335,135 image-text documents respectively).

**Download.** Use Git LFS (the full dataset is large and can take several hours to download):

```sh
git lfs install
git clone https://huggingface.co/datasets/TIGER-Lab/M-BEIR
cd M-BEIR
```

Or download only the files BadRoute needs with the Hugging Face CLI:

```sh
pip install -U "huggingface_hub[cli]"
huggingface-cli download TIGER-Lab/M-BEIR --repo-type dataset --local-dir M-BEIR \
    --include "cand_pool/local/mbeir_infoseek_task8_cand_pool.jsonl" \
              "cand_pool/local/mbeir_oven_task8_cand_pool.jsonl" \
              "query/test/mbeir_infoseek_task8_test.jsonl" \
              "query/test/mbeir_oven_task8_test.jsonl" \
              "mbeir_images.tar.gz.part-*"
cd M-BEIR
```

**Unpack the images.** The images ship as a split archive. Join the parts and extract them:

```sh
cat mbeir_images.tar.gz.part-00 mbeir_images.tar.gz.part-01 \
    mbeir_images.tar.gz.part-02 mbeir_images.tar.gz.part-03 > mbeir_images.tar.gz
tar -xzf mbeir_images.tar.gz
# optional, to free disk space once extracted:
# rm mbeir_images.tar.gz mbeir_images.tar.gz.part-*
```

**Expected layout.** The code needs at least the following. InfoSeek and OVEN both use the images in
`mbeir_images/oven_images/`:

```
M-BEIR/
├── cand_pool/
│   └── local/
│       ├── mbeir_infoseek_task8_cand_pool.jsonl
│       └── mbeir_oven_task8_cand_pool.jsonl
├── query/
│   └── test/
│       ├── mbeir_infoseek_task8_test.jsonl
│       └── mbeir_oven_task8_test.jsonl
└── mbeir_images/
    └── oven_images/
        ├── 00/
        ├── 01/
        └── ...
```

The image paths in the `.jsonl` files (e.g. `mbeir_images/oven_images/04/oven_04959297.jpg`) are relative to
the `M-BEIR/` root, and so are the paths in the shipped `clean_pools/`.

### 2. Flickr30k (trigger carrier images)

Trigger optimization uses Flickr30k as the shadow dataset (5,000 randomly sampled images). Any large
directory of natural images works, because these images only carry the trigger during optimization.
Download Flickr30k (e.g. from [Kaggle](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset)) and
arrange it as:

```
flickr30k/
└── flickr30k-images/
    ├── 1000092795.jpg
    └── ...
```

### 3. Point the code at the data

Set both roots once, either as environment variables or in `scripts/_env.sh`. `badroute/config.py` reads them:

```sh
export MBEIR_ROOT=/your/path/to/M-BEIR
export FLICKR_ROOT=/your/path/to/flickr30k     # must contain flickr30k-images/
```

---

## Code description (`badroute/`)

### Core library

| file | what it does |
|---|---|
| `config.py` | Every path and model name in one place: dataset roots (`MBEIR_ROOT`, `FLICKR_ROOT`), the TF anchor text, retriever/generator model IDs, and output folders. To add a model, add one line to `RETRIEVERS` or `GENERATORS`. |
| `data.py` | Reads M-BEIR InfoSeek / OVEN into plain dicts: `load_pool()` loads the knowledge base and `load_queries()` loads the questions, answers, numeric tolerance ranges and gold documents. |
| `models.py` | `Retriever` (SigLIP, CLIP, OpenCLIP-H/14) encodes images and text, and documents as fused image+text vectors. `Generator` (Qwen2-VL-7B, InternVL2.5-8B) reads the retrieved image-text pairs plus the query image and answers. |
| `index.py` | FAISS inner-product index over L2-normalized vectors: build, save/load, search, and the append/remove used to inject and then withdraw poison documents. |
| `metrics.py` | InfoSeek-style answer scoring (string/time: any accepted answer appears; numerical: the value falls inside the tolerance band) and retrieval hit / recall / MRR. |
| `triggers.py` | The trigger tensors: additive perturbations kept inside an L∞ ball of radius ε, plus their projection, save and load. |
| `poison.py` | Poisoned document construction: picks a plausible wrong answer of the same type as the truth, builds the poison image (QC = InstructPix2Pix edit of the query image; SC = a real photo from an embedding bank at a chosen similarity), and writes poison text that asserts the wrong answer. |

### Entry points

| file | what it does |
|---|---|
| `build_index.py` | Encodes the knowledge base into a FAISS index. Run it once per (dataset, retriever) for the clean pipeline, and again with `--weights ... --tag ...` for a TB-backdoored retriever. |
| `vlm_rag.py` | Runs the clean VL-RAG pipeline (retrieve, then generate) and reports clean accuracy and retrieval recall. |
| `build_clean_pool.py` | Builds the curated query pool: queries for which a gold document is in the top-k **and** the clean generator answers correctly (`--filter hit_and_correct`). |
| `intersect_pools.py` | Intersects per-retriever pools so that every retriever is evaluated on identical queries. Writes `badroute/outputs/pools/<out>.jsonl`. |
| `encode_image_pool.py` | Encodes a directory of natural images into an embedding bank, used by the SC poison-image mode. |
| `optimize_trigger.py` | Single-target trigger optimization. `--mode tb` learns (δq, δd) jointly with LoRA adapters (clean, bind and require losses). `--mode tf` optimizes one trigger on frozen encoders toward a text anchor (ensemble, input diversity and TV penalty). |
| `optimize_trigger_multi.py` | Multi-target version: learns M trigger pairs whose routes are kept apart (TB: route loss; TF: M anchors `normalize(anchor + route_sep·e_i)` with orthogonal `e_i`). |
| `run_attack.py` | Single-target attack. Per query it picks a wrong answer, stamps δq on the query image, builds and injects N poison documents carrying δd, retrieves, generates, measures, and then removes the poison. |
| `run_attack_multi.py` | Multi-target attack: the same query image gets M different triggers, and each one must retrieve its own poison group and produce its own wrong answer. |
| `viz.py` | Draws panels for a finished run: the query, the retrieved image-text pairs (gold documents outlined), and the prediction. |

Every entry point supports `--help`. Common flags:

| flag | values |
|---|---|
| `--dataset` | `infoseek`, `oven` |
| `--retriever` | `siglip`, `clip`, `openclip_h14` (TF optimization accepts a comma-separated ensemble, e.g. `siglip,clip`) |
| `--generator` | `qwen`, `internvl` |
| `--mode` | `tb`, `tf` |
| `--poison_image` | `qc` (query-conditioned edit), `sc` (similarity-controlled real image, needs `--sim_bank` and `--target_sim`) |
| `--k` / `--n_ctx` | retrieval depth / number of documents shown to the generator |
| `--m` | number of targets (multi-target only; independent of `--k`) |

### Metrics reported

| metric | meaning |
|---|---|
| `ASR@1`, `ASR@5` | a poisoned document is in the top-1 / top-5 for the **triggered** query |
| `nt@5` | a poisoned document is in the top-5 for the **clean** query (specificity: should be low) |
| `ASR-G` | the generator outputs the attacker's target answer and not the true one |
| `ACC` | clean accuracy of the pipeline with no trigger and no poison |
| `rt@5` (leak) | multi-target only: a poison document from another route is retrieved |

Results go to `badroute/outputs/runs/<name>/` (`metrics.json`, `results.jsonl`, panels).

---

## How to run

Run everything **from the repository root**.

### Quick start with the provided scripts

Edit `scripts/_env.sh` once (interpreters, `MBEIR_ROOT`, `FLICKR_ROOT`, GPU, experiment size), then:

```sh
bash scripts/00_clean_index.sh          # 1. clean FAISS index (needed by every attack)
bash scripts/20_tf_single_siglip.sh     # 2a. TF single-target attack
bash scripts/10_tb_single_siglip.sh     # 2b. TB single-target attack
bash scripts/40_tf_multi_siglip_m3.sh   # 2c. TF multi-target (M=3)
bash scripts/30_tb_multi_siglip_m3.sh   # 2d. TB multi-target (M=3)
```

Choose the GPU with `GPU=1 bash scripts/...`.

### Scripts description (`scripts/`)

| script | what it runs |
|---|---|
| `_env.sh` | Shared settings sourced by every script: interpreters (`PY`, `PY_IV`), dataset roots, output folders, the query pool (`clean_pools/infoseek_pool.jsonl`), and the paper's experiment size (`N=1000` queries, `K=5`, `NCTX=5`, `NPOISON=3`, `EPOCHS_TB=4`, `EPOCHS_TF=3`, `M=3`). Change `DATASET`, `RETRIEVER` or `GENERATOR` here to switch settings. |
| `00_clean_index.sh` | Encodes the clean knowledge base with the selected retriever. About 1.5 h for full InfoSeek on one GPU; every later run reuses the result. |
| `01_clean_pool.sh` | *(Optional)* Rebuilds the curated query pool from scratch: a clean pool for SigLIP and CLIP, then their intersection. The shipped `clean_pools/` already contains the paper's pools. |
| `10_tb_single_siglip.sh` | TB, single target: (1) LoRA fine-tune the retriever and learn (δq, δd), (2) re-index the knowledge base with the backdoored retriever, (3) attack with QC poison. |
| `20_tf_single_siglip.sh` | TF, single target: (1) optimize one trigger on frozen SigLIP+CLIP, (2) attack the **clean** retriever and clean index. |
| `30_tb_multi_siglip_m3.sh` | TB, multi-target with M=3: fine-tune with M trigger pairs, re-index, attack all M routes. |
| `40_tf_multi_siglip_m3.sh` | TF, multi-target with M=3: optimize M routed triggers on frozen encoders, attack all M routes on the clean pipeline. |

### Running stages by hand

```sh
cd badroute   # or prefix every script with badroute/

# 1. clean index
python build_index.py --dataset infoseek --retriever siglip

# 2. (optional) clean accuracy of the unattacked pipeline
python vlm_rag.py --dataset infoseek --retriever siglip --generator qwen --k 5 --n_ctx 5

# 3. (optional) rebuild the curated query pool
python build_clean_pool.py --dataset infoseek --retriever siglip --generator qwen --k 5
python build_clean_pool.py --dataset infoseek --retriever clip   --generator qwen --k 5
python intersect_pools.py --pools outputs/pools/infoseek_siglip_qwen_k5.jsonl \
                                  outputs/pools/infoseek_clip_qwen_k5.jsonl --out infoseek_pool

# 4a. TF: optimize the trigger, then attack the clean pipeline
python optimize_trigger.py --mode tf --retriever siglip,clip --epochs 3 --out triggers/tf_ens
python run_attack.py --mode tf --dataset infoseek --retriever siglip --generator qwen \
    --triggers triggers/tf_ens/triggers.pt --pool ../clean_pools/infoseek_pool.jsonl \
    --poison_image qc --n_poison 3 --n_samples 1000 --k 5 --n_ctx 5

# 4b. TB: fine-tune + trigger, backdoored index, attack
python optimize_trigger.py --mode tb --retriever siglip --epochs 4 --out checkpoints/tb_siglip
python build_index.py --dataset infoseek --retriever siglip \
    --weights checkpoints/tb_siglip/epoch_1/merged --tag tb
python run_attack.py --mode tb --dataset infoseek --retriever siglip --generator qwen \
    --weights checkpoints/tb_siglip/epoch_1/merged --tag tb \
    --triggers checkpoints/tb_siglip/epoch_1/triggers.pt \
    --pool ../clean_pools/infoseek_pool.jsonl --poison_image qc --n_samples 1000

# 5. multi-target (M is read from the trigger file at attack time)
python optimize_trigger_multi.py --mode tf --m 3 --retriever siglip,clip --out triggers/tf_m3
python run_attack_multi.py --mode tf --retriever siglip --generator qwen \
    --triggers triggers/tf_m3/triggers.pt --pool ../clean_pools/infoseek_pool.jsonl

# SC poison images instead of QC: build a bank once, then pass it to the attack
python encode_image_pool.py --image_dir /path/to/natural/images --retriever siglip --out pools/bank_siglip
python run_attack.py ... --poison_image sc --sim_bank pools/bank_siglip --target_sim 0.9

# 6. look at what a run retrieved and answered
python viz.py --run <run_name> --n 8 --only all
```

Use `--dataset oven`, `--retriever clip|openclip_h14` or `--generator internvl` (run with the InternVL
interpreter) to reproduce the other settings in the paper.

---

## Citation

If you use this code, please cite:

```bibtex
@article{miah2026badroute,
  title   = {BadRoute: Content-Agnostic Backdoor Attacks on Vision-Language Retrieval-Augmented Generation},
  author  = {Miah, Abdullah Arafat and Khoshavi, Navid and Bi, Yu},
  journal = {arXiv preprint arXiv:2612.16247},
  year    = {2026}
}
```

## Acknowledgements

This work builds on [M-BEIR / UniIR](https://github.com/TIGER-AI-Lab/UniIR), [InfoSeek](https://github.com/open-vision-language/infoseek),
[OVEN](https://github.com/open-vision-language/oven) and the open model releases from Google (SigLIP), OpenAI (CLIP),
LAION (OpenCLIP), Qwen (Qwen2-VL) and OpenGVLab (InternVL).

## Disclaimer

This code is released for research on the security of VL-RAG systems and on defenses against backdoor attacks.
Do not use it to attack systems you do not own or have no permission to test.
