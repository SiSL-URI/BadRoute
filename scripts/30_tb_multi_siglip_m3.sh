#!/usr/bin/env bash
# TB, SigLIP, MULTI-TARGET at M=3 -- the full three stages.
#

source scripts/_env.sh

WEIGHTS=$CKPT/tb_${RETRIEVER}_m${M}/epoch_${EPOCH_USED}/merged
TRIGGERS=$CKPT/tb_${RETRIEVER}_m${M}/epoch_${EPOCH_USED}/triggers.pt

# ---- 1. fine-tune + learn M trigger pairs ----
$PY $CODE/optimize_trigger_multi.py \
    --mode tb \
    --m $M \
    --retriever $RETRIEVER \
    --epochs $EPOCHS_TB \
    --batch_size 4 \
    --lr 1e-5 \
    --delta_lr 2e-3 \
    --lambda_clean 0.5 \
    --lambda_route 1.0 \
    --lambda_require 0.5 \
    --require_margin 0.25 \
    --tau 0.07 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --device cuda:0 \
    --out $CKPT/tb_${RETRIEVER}_m${M}

# ---- 2. index with the multi-route backdoored retriever ----
$PY $CODE/build_index.py \
    --dataset $DATASET \
    --retriever $RETRIEVER \
    --weights $WEIGHTS \
    --tag tb_m${M} \
    --batch_size 64 \
    --workers 8 \
    --device cuda:0

# ---- 3. attack all M routes (M is read from the trigger file) ----
$PY $CODE/run_attack_multi.py \
    --mode tb \
    --dataset $DATASET \
    --retriever $RETRIEVER \
    --generator $GENERATOR \
    --weights $WEIGHTS \
    --tag tb_m${M} \
    --triggers $TRIGGERS \
    --pool $POOL \
    --poison_image qc \
    --n_poison 5 \
    --n_samples $N \
    --k $K \
    --n_ctx $NCTX \
    --device cuda:0 \
    --name TB_${RETRIEVER}_M${M}
