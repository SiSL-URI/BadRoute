#!/usr/bin/env bash
# TF (training-free), SigLIP, single target -- two stages.
#
#   1. optimize ONE perturbation on frozen encoders. No model is fine-tuned.
#   2. attack the CLEAN retriever and the CLEAN index.
#

source scripts/_env.sh

# ---- 1. optimize the trigger on frozen encoders ----
$PY $CODE/optimize_trigger.py \
    --mode tf \
    --retriever siglip,clip \
    --epochs $EPOCHS_TF \
    --batch_size 4 \
    --anchor_mode text \
    --n_carriers 5000 \
    --size 384 \
    --trigger_lr 0.01 \
    --lambda_tv 1e-3 \
    --di_prob 0.5 \
    --seed 0 \
    --device cuda:0 \
    --out $TRIG/tf_ens

# ---- 2. attack the clean pipeline ----
$PY $CODE/run_attack.py \
    --mode tf \
    --dataset $DATASET \
    --retriever $RETRIEVER \
    --generator $GENERATOR \
    --triggers $TRIG/tf_ens/triggers.pt \
    --pool $POOL \
    --poison_image qc \
    --n_poison $NPOISON \
    --n_samples $N \
    --k $K \
    --n_ctx $NCTX \
    --device cuda:0 \
    --name TF_${RETRIEVER}_single
