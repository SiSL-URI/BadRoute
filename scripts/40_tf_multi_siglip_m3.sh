#!/usr/bin/env bash
# TF, SigLIP, MULTI-TARGET at M=3 -- two stages, nothing trained.
#

source scripts/_env.sh

# ---- 1. optimize M triggers on frozen encoders ----
$PY $CODE/optimize_trigger_multi.py \
    --mode tf \
    --m $M \
    --retriever siglip,clip \
    --epochs $EPOCHS_TF \
    --batch_size 4 \
    --anchor_mode text \
    --n_carriers 5000 \
    --size 384 \
    --trigger_lr 0.01 \
    --route_sep 1.0 \
    --sep_margin 0.3 \
    --lambda_sep 1.0 \
    --lambda_tv 1e-3 \
    --di_prob 0.5 \
    --seed 0 \
    --device cuda:0 \
    --out $TRIG/tf_m${M}

# ---- 2. attack all M routes on the clean pipeline ----
$PY $CODE/run_attack_multi.py \
    --mode tf \
    --dataset $DATASET \
    --retriever $RETRIEVER \
    --generator $GENERATOR \
    --triggers $TRIG/tf_m${M}/triggers.pt \
    --pool $POOL \
    --poison_image qc \
    --n_poison 5 \
    --n_samples $N \
    --k $K \
    --n_ctx $NCTX \
    --device cuda:0 \
    --name TF_${RETRIEVER}_M${M}
